"""Smart Room Monitor — Pure OpenCV GUI (Object Marking + Simple Search + Vectors).

Uses ONLY OpenCV, NumPy, and PySide6. No YOLO, SAM2.1, DINOv2, or ONNX models.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(getattr(cv2, "LOG_LEVEL_ERROR", 3))


DARK_STYLE = """
QWidget { background: #12151c; color: #e8ecf2; font-family: "Segoe UI", sans-serif; font-size: 13px; }
QPushButton { background: #232a38; border: 1px solid #354057; border-radius: 6px; padding: 7px 14px; }
QPushButton:hover { background: #2e384b; }
QPushButton:disabled { color: #6c7689; background: #181c26; }
QPushButton#primary { background: #2b6cb0; border-color: #3b82f6; font-weight: 600; }
QPushButton#primary:hover { background: #3182ce; }
QComboBox, QSpinBox { background: #1a202c; border: 1px solid #354057; border-radius: 5px; padding: 4px 8px; }
QScrollArea { border: 1px solid #262e3e; background: #0d1016; }
QLabel#status { color: #a0aec0; padding: 4px 2px; }
"""


def setup_logger() -> logging.Logger:
    """Create and configure a file logger writing to logs/app.log."""
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "app.log"
    logger = logging.getLogger("smart_room_opencv")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


LOG = setup_logger()


def _bgr_to_pixmap(frame: np.ndarray, max_w: int = 960, max_h: int = 600) -> QPixmap:
    rgb = np.ascontiguousarray(frame)
    h, w = rgb.shape[:2]
    q = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_BGR888).copy()
    q = q.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.FastTransformation)
    return QPixmap.fromImage(q)


def refine_selection_bbox(frame: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Tighten a loose rectangle around the foreground object using pure OpenCV."""
    if frame is None or frame.ndim != 3:
        return rect
    x, y, w, h = (int(v) for v in rect)
    H, W = frame.shape[:2]
    x = max(0, min(W - 1, x))
    y = max(0, min(H - 1, y))
    w = max(1, min(W - x, w))
    h = max(1, min(H - y, h))
    if min(w, h) < 12:
        return (x, y, w, h)

    patch = frame[y:y + h, x:x + w]
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([
        lab[:2, :].reshape(-1, 3), lab[-2:, :].reshape(-1, 3),
        lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg_med, axis=2)

    fg_mask = None
    try:
        gc_mask = np.full((h, w), cv2.GC_PR_FGD, dtype=np.uint8)
        gc_mask[:2, :] = cv2.GC_BGD
        gc_mask[-2:, :] = cv2.GC_BGD
        gc_mask[:, :2] = cv2.GC_BGD
        gc_mask[:, -2:] = cv2.GC_BGD
        hi = float(np.percentile(dist, 70))
        if hi >= 8.0:
            cy1, cy2 = h // 5, h - h // 5
            cx1, cx2 = w // 5, w - w // 5
            gc_mask[cy1:cy2, cx1:cx2][dist[cy1:cy2, cx1:cx2] >= hi] = cv2.GC_FGD
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(patch, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        cand = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if np.count_nonzero(cand) >= max(16, int(0.10 * w * h)):
            fg_mask = cand
    except Exception:
        fg_mask = None

    if fg_mask is None:
        d8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, otsu = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edges = cv2.dilate(cv2.Canny(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 40, 120), np.ones((3, 3), np.uint8))
        fg_mask = cv2.bitwise_or(otsu, edges)
        fg_mask[:2, :] = 0
        fg_mask[-2:, :] = 0
        fg_mask[:, :2] = 0
        fg_mask[:, -2:] = 0

    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg_mask, 8)
    if n <= 1:
        return (x, y, w, h)
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)]
    max_area = max(areas)
    xs, ys, x2s, y2s = [], [], [], []
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) >= max(12, int(0.15 * max_area)):
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            xs.append(bx); ys.append(by); x2s.append(bx + bw); y2s.append(by + bh)
    if not xs:
        return (x, y, w, h)
    rx = max(0, min(xs) - 1)
    ry = max(0, min(ys) - 1)
    rx2 = min(w, max(x2s) + 1)
    ry2 = min(h, max(y2s) + 1)
    rw, rh = int(rx2 - rx), int(ry2 - ry)
    if rw < max(8, int(w * 0.25)) or rh < max(8, int(h * 0.25)) or rw * rh < 0.15 * w * h:
        return (x, y, w, h)
    return (int(x + rx), int(y + ry), rw, rh)


def refine_freeform_selection(
    frame: np.ndarray,
    points: list[tuple[int, int]],
    *,
    auto_tighten: bool = True,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Convert a freehand polygon into a tight (bbox, mask) pair using pure OpenCV."""
    if frame is None or frame.ndim != 3 or len(points) < 3:
        return None
    H, W = frame.shape[:2]
    pts = np.asarray(points, dtype=np.int32).reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
    x, y, w, h = cv2.boundingRect(pts)
    if w < 8 or h < 8:
        return None

    local_pts = pts - np.array([[x, y]], dtype=np.int32)
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [local_pts], 255)
    poly_area = int(np.count_nonzero(poly_mask))
    if poly_area < 24:
        return None

    final_mask = poly_mask
    if auto_tighten and min(w, h) >= 12:
        patch = frame[y:y + h, x:x + w]
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_pixels = lab[poly_mask == 0]
        if len(bg_pixels) < 16:
            bg_pixels = np.concatenate([
                lab[:2, :].reshape(-1, 3), lab[-2:, :].reshape(-1, 3),
                lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3),
            ], axis=0)
        bg_med = np.median(bg_pixels, axis=0)
        dist = np.linalg.norm(lab - bg_med, axis=2)
        try:
            gc_mask = np.where(poly_mask > 0, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
            inside_dist = dist[poly_mask > 0]
            hi = float(np.percentile(inside_dist, 70)) if inside_dist.size else 0.0
            if hi >= 8.0:
                gc_mask[(poly_mask > 0) & (dist >= hi)] = cv2.GC_FGD
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(patch, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            cand = np.where(((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) & (poly_mask > 0), 255, 0).astype(np.uint8)
            cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if np.count_nonzero(cand) >= max(24, int(0.18 * poly_area)):
                final_mask = cand
        except Exception:
            final_mask = poly_mask

    ys, xs = np.nonzero(final_mask)
    if len(xs) < 24:
        return (int(x), int(y), int(w), int(h)), poly_mask
    rx1, ry1 = max(0, int(xs.min()) - 1), max(0, int(ys.min()) - 1)
    rx2, ry2 = min(w, int(xs.max()) + 2), min(h, int(ys.max()) + 2)
    rw, rh = int(rx2 - rx1), int(ry2 - ry1)
    if rw < 8 or rh < 8:
        return (int(x), int(y), int(w), int(h)), poly_mask
    return (int(x + rx1), int(y + ry1), rw, rh), final_mask[ry1:ry2, rx1:rx2].copy()


def search_object_opencv(
    frame: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None = None,
    scales: tuple[float, ...] = (0.65, 0.80, 1.0, 1.20),
    min_score: float = 0.62,
) -> tuple[tuple[int, int, int, int], float] | None:
    """Simple multi-scale OpenCV template search (no AI models)."""
    if frame is None or template is None or template.size == 0:
        return None
    fh, fw = frame.shape[:2]
    th, tw = template.shape[:2]
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_tmpl = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

    best_score = -1.0
    best_box = None
    for s in scales:
        nw, nh = max(8, round(tw * s)), max(8, round(th * s))
        if nw >= fw or nh >= fh:
            continue
        scaled_t = cv2.resize(gray_tmpl, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if mask is not None and mask.shape[:2] == (th, tw):
            scaled_m = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            res = cv2.matchTemplate(gray_frame, scaled_t, cv2.TM_CCOEFF_NORMED, mask=scaled_m)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        else:
            res = cv2.matchTemplate(gray_frame, scaled_t, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score = float(max_val)
            best_box = (int(max_loc[0]), int(max_loc[1]), int(nw), int(nh))

    if best_box is not None and best_score >= min_score:
        return best_box, best_score
    return None


class ObjectCaptureDialog(QDialog):
    """Draw a freehand outline or rectangle on a frozen camera frame (pure OpenCV)."""

    def __init__(self, frame: np.ndarray, title: str = "Mark object", parent=None, *, auto_tighten: bool = True, freehand: bool = True):
        super().__init__(parent)
        self.frame = frame.copy()
        self.rectangle: tuple[int, int, int, int] | None = None
        self.mask: np.ndarray | None = None
        self._raw_rectangle: tuple[int, int, int, int] | None = None
        self._lasso: list[tuple[int, int]] = []
        self._drawing = False
        self._start = None
        self._end = None
        self.setWindowTitle(title)
        self.resize(1020, 730)

        root = QVBoxLayout(self)
        instructions = QLabel("Draw freely around ONE object (Freehand) or switch to Rectangle. Minimum 8 × 8 pixels.")
        instructions.setWordWrap(True)
        root.addWidget(instructions)

        H, W = frame.shape[:2]
        self._fit_scale = min(940 / W, 555 / H, 1.0)
        self._image_w = max(1, round(W * self._fit_scale))
        self._image_h = max(1, round(H * self._fit_scale))

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Mode:"))
        self.draw_mode = QComboBox()
        self.draw_mode.addItem("Freehand", "freehand")
        self.draw_mode.addItem("Rectangle", "rect")
        self.draw_mode.setCurrentIndex(0 if freehand else 1)
        self.draw_mode.currentIndexChanged.connect(self._mode_changed)
        controls.addWidget(self.draw_mode)

        controls.addWidget(QLabel("Zoom:"))
        self.zoom = QComboBox()
        self.zoom.addItem("Fit", 1)
        self.zoom.addItem("2×", 2)
        self.zoom.addItem("4×", 4)
        self.zoom.currentIndexChanged.connect(self._set_zoom)
        controls.addWidget(self.zoom)

        self.auto_tighten_box = QCheckBox("Auto-tighten (OpenCV GrabCut)")
        self.auto_tighten_box.setChecked(auto_tighten)
        self.auto_tighten_box.toggled.connect(self._apply_selection_refinement)
        controls.addWidget(self.auto_tighten_box)
        controls.addStretch(1)
        root.addLayout(controls)

        self.image = QLabel()
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setFixedSize(self._image_w, self._image_h)
        self.image.setMouseTracking(True)
        self.image.mousePressEvent = self._press
        self.image.mouseMoveEvent = self._move
        self.image.mouseReleaseEvent = self._release

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.scroll.setWidget(self.image)
        self.scroll.setMinimumHeight(350)
        root.addWidget(self.scroll, 1)

        self.info = QLabel("Trace around the object and click Save.")
        root.addWidget(self.info)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._draw()

    def _is_freehand(self) -> bool:
        return self.draw_mode.currentData() == "freehand"

    def _mode_changed(self):
        self.rectangle = None
        self.mask = None
        self._raw_rectangle = None
        self._lasso = []
        self._start = None
        self._end = None
        self._drawing = False
        self._draw()

    def _set_zoom(self, _index):
        factor = int(self.zoom.currentData() or 1)
        scale = min(self._fit_scale * factor, 5000 / max(self.frame.shape[:2]))
        self._image_w = max(1, round(self.frame.shape[1] * scale))
        self._image_h = max(1, round(self.frame.shape[0] * scale))
        self.image.setFixedSize(self._image_w, self._image_h)
        self._draw()

    def _frame_point(self, ev):
        x = min(max(0.0, float(ev.position().x())), self._image_w - 1)
        y = min(max(0.0, float(ev.position().y())), self._image_h - 1)
        return (
            min(self.frame.shape[1] - 1, round(x * self.frame.shape[1] / self._image_w)),
            min(self.frame.shape[0] - 1, round(y * self.frame.shape[0] / self._image_h)),
        )

    def _press(self, ev):
        if ev.button() == Qt.LeftButton:
            pt = self._frame_point(ev)
            self.rectangle = None
            self.mask = None
            self._raw_rectangle = None
            self._drawing = True
            if self._is_freehand():
                self._lasso = [pt]
                self._start = None
                self._end = None
            else:
                self._lasso = []
                self._start = pt
                self._end = pt
            self._draw()

    def _move(self, ev):
        if not self._drawing:
            return
        pt = self._frame_point(ev)
        if self._is_freehand():
            if not self._lasso or (abs(pt[0] - self._lasso[-1][0]) + abs(pt[1] - self._lasso[-1][1])) >= 2:
                self._lasso.append(pt)
                self._draw()
        elif self._start is not None:
            self._end = pt
            self._draw()

    def _release(self, ev):
        if not self._drawing:
            return
        self._drawing = False
        pt = self._frame_point(ev)
        if self._is_freehand():
            if not self._lasso or pt != self._lasso[-1]:
                self._lasso.append(pt)
            self._apply_selection_refinement()
            return
        if self._start is None:
            return
        self._end = pt
        (x1, y1), (x2, y2) = self._start, self._end
        x, y = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        self._raw_rectangle = (x, y, w, h) if w >= 8 and h >= 8 else None
        self._start = None
        self._apply_selection_refinement()

    def _apply_selection_refinement(self):
        if self._is_freehand():
            if len(self._lasso) < 3:
                self.rectangle = None
                self.mask = None
                self._draw()
                self.info.setText("Trace a closed loop around the object (at least 8 × 8 pixels).")
                return
            res = refine_freeform_selection(
                self.frame, self._lasso, auto_tighten=self.auto_tighten_box.isChecked()
            )
            if res is None:
                self.rectangle = None
                self.mask = None
                self._draw()
                self.info.setText("Too small. Trace at least 8 × 8 pixels.")
                return
            self.rectangle, self.mask = res
            _, _, tw, th = self.rectangle
            fg_px = int(np.count_nonzero(self.mask >= 128))
            self.info.setText(f"Freehand selected: {tw} × {th} px ({fg_px} object pixels). Save when ready.")
            self._draw()
            return

        self.mask = None
        if not self._raw_rectangle:
            self.rectangle = None
            self._draw()
            self.info.setText("Too small. Drag at least 8 × 8 pixels.")
            return
        rx, ry, rw, rh = self._raw_rectangle
        if self.auto_tighten_box.isChecked():
            refined = refine_selection_bbox(self.frame, self._raw_rectangle)
            self.rectangle = refined
            _, _, tw, th = refined
            if (tw, th) != (rw, rh):
                self.info.setText(f"Selected: {rw} × {rh} → tightened to {tw} × {th} px. Save when ready.")
            else:
                self.info.setText(f"Selected: {tw} × {th} px. Save when ready.")
        else:
            self.rectangle = self._raw_rectangle
            self.info.setText(f"Selected: {rw} × {rh} px. Save when ready.")
        self._draw()

    def _draw(self):
        mode = cv2.INTER_AREA if self._image_w < self.frame.shape[1] else cv2.INTER_NEAREST
        img = cv2.resize(self.frame, (self._image_w, self._image_h), interpolation=mode)
        sx, sy = self._image_w / self.frame.shape[1], self._image_h / self.frame.shape[0]
        if self._drawing and self._is_freehand() and len(self._lasso) >= 2:
            pts = np.asarray([(round(px * sx), round(py * sy)) for px, py in self._lasso], dtype=np.int32)
            cv2.polylines(img, [pts], False, (0, 255, 255), 2)
        elif self.rectangle and self.mask is not None:
            x, y, w, h = self.rectangle
            dx1, dy1 = round(x * sx), round(y * sy)
            dx2, dy2 = max(dx1 + 1, round((x + w) * sx)), max(dy1 + 1, round((y + h) * sy))
            dw, dh = dx2 - dx1, dy2 - dy1
            scaled_mask = cv2.resize(self.mask, (dw, dh), interpolation=cv2.INTER_NEAREST)
            roi = img[dy1:dy2, dx1:dx2]
            if roi.shape[:2] == scaled_mask.shape[:2]:
                fg = scaled_mask >= 128
                tint = roi.copy()
                tint[fg] = (0, 220, 100)
                cv2.addWeighted(tint, 0.28, roi, 0.72, 0.0, roi)
                contours, _ = cv2.findContours(scaled_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(roi, contours, -1, (0, 255, 120), 2)
        elif self._start is not None and self._end is not None:
            x, y = self._start
            xx, yy = self._end
            r = (min(x, xx), min(y, yy), abs(xx - x), abs(yy - y))
            cv2.rectangle(
                img,
                (round(r[0] * sx), round(r[1] * sy)),
                (round((r[0] + r[2]) * sx), round((r[1] + r[3]) * sy)),
                (0, 255, 255),
                2,
            )
        elif self.rectangle:
            x, y, w, h = self.rectangle
            cv2.rectangle(
                img,
                (round(x * sx), round(y * sy)),
                (round((x + w) * sx), round((y + h) * sy)),
                (0, 255, 255),
                2,
            )
        self.image.setPixmap(_bgr_to_pixmap(img, self._image_w, self._image_h))

    def _accept(self):
        if self.rectangle is None:
            QMessageBox.warning(self, "Selection", "Mark an object of at least 8 × 8 pixels first.")
            return
        self.accept()


class MainWindow(QMainWindow):
    """Minimal Dark Mode GUI: Live Camera + Object Marking + Simple OpenCV Search & Vector."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Room Monitor — OpenCV Only")
        self.resize(1020, 740)
        self.setStyleSheet(DARK_STYLE)

        self._cap: cv2.VideoCapture | None = None
        self._last_frame: np.ndarray | None = None
        self._template: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._origin_box: tuple[int, int, int, int] | None = None
        self._current_box: tuple[int, int, int, int] | None = None
        self._last_logged_found: bool | None = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        top = QHBoxLayout()
        top.addWidget(QLabel("Camera:"))
        self.camera_idx = QSpinBox()
        self.camera_idx.setRange(0, 10)
        top.addWidget(self.camera_idx)

        self.start_btn = QPushButton("Start Camera")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self._toggle_camera)
        top.addWidget(self.start_btn)

        self.mark_btn = QPushButton("Mark Object")
        self.mark_btn.setEnabled(False)
        self.mark_btn.clicked.connect(self._mark_object)
        top.addWidget(self.mark_btn)

        self.clear_btn = QPushButton("Clear Target")
        self.clear_btn.setEnabled(False)
        self.clear_btn.clicked.connect(self._clear_target)
        top.addWidget(self.clear_btn)

        top.addStretch(1)
        layout.addLayout(top)

        self.preview = QLabel("Click 'Start Camera' to begin.")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(640, 420)
        self.preview.setStyleSheet("background: #0d1016; border: 1px solid #262e3e; border-radius: 6px;")
        layout.addWidget(self.preview, 1)

        self.status_label = QLabel("Ready (pure OpenCV mode — no AI models).")
        self.status_label.setObjectName("status")
        layout.addWidget(self.status_label)

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_frame)
        LOG.info("Application window initialized")

    def _toggle_camera(self):
        if self._cap is not None:
            self._timer.stop()
            self._cap.release()
            self._cap = None
            self.start_btn.setText("Start Camera")
            self.mark_btn.setEnabled(False)
            self.status_label.setText("Camera stopped.")
            LOG.info("Camera stopped")
            return
        idx = int(self.camera_idx.value())
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            LOG.error("Could not open camera index %d", idx)
            QMessageBox.warning(self, "Camera", f"Could not open camera index {idx}.")
            return
        self._cap = cap
        self.start_btn.setText("Stop Camera")
        self.mark_btn.setEnabled(True)
        self.status_label.setText(f"Camera {idx} running. Click 'Mark Object' to select an object.")
        LOG.info("Camera %d started", idx)
        self._timer.start()

    def _mark_object(self):
        if self._last_frame is None:
            return
        dlg = ObjectCaptureDialog(self._last_frame, "Mark object to track (OpenCV)", self)
        if dlg.exec() != QDialog.Accepted or dlg.rectangle is None:
            LOG.info("Object marking canceled")
            return
        x, y, w, h = dlg.rectangle
        self._template = self._last_frame[y:y + h, x:x + w].copy()
        self._mask = dlg.mask.copy() if dlg.mask is not None else None
        self._origin_box = (x, y, w, h)
        self._current_box = (x, y, w, h)
        self._last_logged_found = None
        self.clear_btn.setEnabled(True)
        self.status_label.setText(f"Object saved ({w} × {h} px). Searching with OpenCV template matching...")
        LOG.info("Object marked: box=(%d, %d, %d, %d), has_mask=%s", x, y, w, h, self._mask is not None)

    def _clear_target(self):
        self._template = None
        self._mask = None
        self._origin_box = None
        self._current_box = None
        self._last_logged_found = None
        self.clear_btn.setEnabled(False)
        self.status_label.setText("Target cleared.")
        LOG.info("Target cleared")

    def _on_frame(self):
        if self._cap is None:
            return
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return
        self._last_frame = frame.copy()
        display = frame.copy()

        if self._template is not None and self._origin_box is not None:
            hit = search_object_opencv(frame, self._template, self._mask)
            ox, oy, ow, oh = self._origin_box
            oc = (ox + ow // 2, oy + oh // 2)
            # Origin box (blue)
            cv2.rectangle(display, (ox, oy), (ox + ow, oy + oh), (255, 160, 0), 2)

            if hit is not None:
                (cx, cy, cw, ch), score = hit
                self._current_box = (cx, cy, cw, ch)
                cc = (cx + cw // 2, cy + ch // 2)
                dist_px = math.hypot(cc[0] - oc[0], cc[1] - oc[1])
                # Current match box (green)
                cv2.rectangle(display, (cx, cy), (cx + cw, cy + ch), (0, 230, 120), 2)
                # Motion vector arrow when moved
                if dist_px >= 6.0:
                    cv2.arrowedLine(display, oc, cc, (0, 255, 255), 2, tipLength=0.18)
                label = f"OpenCV ({score:.2f}) | {dist_px:.0f} px"
                cv2.putText(display, label, (cx, max(20, cy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                self.status_label.setText(f"Found | score={score:.2f} | shift={dist_px:.1f} px")
                if self._last_logged_found is not True:
                    LOG.info("Target found: score=%.2f, shift=%.1f px, box=(%d, %d, %d, %d)", score, dist_px, cx, cy, cw, ch)
                    self._last_logged_found = True
            else:
                self.status_label.setText("Searching (pure OpenCV)...")
                if self._last_logged_found is not False:
                    LOG.info("Target lost — searching")
                    self._last_logged_found = False

        self.preview.setPixmap(_bgr_to_pixmap(display, max(320, self.preview.width()), max(240, self.preview.height())))

    def closeEvent(self, event):
        self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        LOG.info("Application closed")
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
