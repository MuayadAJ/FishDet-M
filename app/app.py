"""FishDet-M - Fish Detection App (PyQt5 desktop GUI).

Rebuild of the FishDet-M App demo: load an image or a folder, pick a
YOLO model, set a confidence threshold, run detection on one image or on
a whole folder (with a per-image delay), browse with Previous/Next, and
save the annotated result.

Models: every *.pt file found in the models directory is listed in the
Model dropdown. The directory defaults to the folder containing this
script and can be overridden with --models-dir or FISHDET_MODELS_DIR.
Models are only loaded (and ultralytics only imported) when detection runs.
"""

import argparse
import os
import re
import sys
import time

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSizePolicy, QSlider, QSpinBox, QTextBrowser,
    QVBoxLayout, QWidget,
)

APP_TITLE = "Fish Detection App"
GUIDE_TITLE = "FishDet-M - User Guide"
FOOTER_TEXT = "All rights reserved © Lyes Saad Saoud 2025"
CONTACT_TEXT = "For feedback, support, or collaboration inquiries, please contact the FishDet-M team."
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff")
BOX_COLOR_BGR = (255, 0, 0)  # blue boxes, as in the demo

# --------------------------------------------------------------------------
# Assets and cross-platform styling
# --------------------------------------------------------------------------
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
PLACEHOLDER_PNG = os.path.join(ASSETS_DIR, "detection_icon.png")  # cropped from the demo video


def asset_url(name):
    """Path usable inside a Qt stylesheet url() on Windows and Linux."""
    return os.path.join(ASSETS_DIR, name).replace("\\", "/")


def app_icon():
    return QIcon(PLACEHOLDER_PNG) if os.path.isfile(PLACEHOLDER_PNG) else QIcon()


# Windows-11-like look for the dropdown and the spin box, drawn with our own chevrons so
# it renders the same on every platform (otherwise Qt uses the native OS style: Fluent
# chevrons on Windows 11, Fusion arrows on Linux).
WINDOW_BG = "#f3f3f3"
BASE_QSS = f"""
QWidget {{ background: {WINDOW_BG}; font-size: 10pt; color: #1f1f1f; }}
QComboBox, QSpinBox {{
    background: #ffffff; border: 1px solid #e5e5e5; border-bottom: 1px solid #c8c8c8;
    border-radius: 4px; padding: 4px 8px; min-height: 22px;
}}
QComboBox {{ combobox-popup: 0; }}  /* drop-down list below the box, max 10 rows + scrollbar */
QComboBox:hover, QSpinBox:hover {{ background: #fafafa; }}
QComboBox:focus, QSpinBox:focus {{ border-bottom: 2px solid #8a8a8a; }}
QComboBox:disabled, QSpinBox:disabled {{ color: #a0a0a0; background: #f9f9f9; }}
QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: center right;
    width: 28px; border: none; background: transparent;
}}
QComboBox::down-arrow {{ image: url({asset_url("chevron_down.svg")}); width: 14px; height: 14px; }}
QComboBox::down-arrow:disabled {{ image: url({asset_url("chevron_down_disabled.svg")}); }}
QComboBox QAbstractItemView {{
    background: #ffffff; border: 1px solid #e0e0e0; outline: 0; padding: 2px;
    selection-background-color: #e8e8e8; selection-color: #1f1f1f;
}}
QSpinBox {{ padding-right: 56px; }}
QSpinBox::up-button, QSpinBox::down-button {{
    subcontrol-origin: border; width: 24px; border: none; background: transparent;
    border-radius: 3px; margin: 3px 0;
}}
QSpinBox::up-button {{ subcontrol-position: center right; right: 28px; }}
QSpinBox::down-button {{ subcontrol-position: center right; right: 3px; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: #ececec; }}
QSpinBox::up-arrow {{ image: url({asset_url("chevron_up.svg")}); width: 14px; height: 14px; }}
QSpinBox::down-arrow {{ image: url({asset_url("chevron_down.svg")}); width: 14px; height: 14px; }}
QSpinBox::up-arrow:disabled, QSpinBox::up-arrow:off {{ image: url({asset_url("chevron_up_disabled.svg")}); }}
QSpinBox::down-arrow:disabled, QSpinBox::down-arrow:off {{ image: url({asset_url("chevron_down_disabled.svg")}); }}
"""


# --------------------------------------------------------------------------
# Image I/O and drawing helpers
# --------------------------------------------------------------------------
def read_image_bgr(path):
    """Read any supported image as a BGR uint8 array (handles GIF/TIFF via Pillow)."""
    data = np.fromfile(path, dtype=np.uint8)  # works with non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        try:
            from PIL import Image
            with Image.open(path) as im:
                img = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:
            img = None
    return img


def bgr_to_qpixmap(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def draw_detections(img, detections):
    """Draw blue boxes with 'Fish 0.92'-style labels. detections: [(x1,y1,x2,y2,score,name)]."""
    out = img.copy()
    h, w = out.shape[:2]
    thick = max(1, round(min(h, w) / 400))
    font_scale = min(1.2, max(0.3, min(h, w) / 1000))  # labels scale with the image size
    for x1, y1, x2, y2, score, name in detections:
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR_BGR, thick)
        label = f"{name} {score:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thick - 1))
        ty = y1 - th - base - 2 if y1 - th - base - 2 > 0 else y1
        cv2.rectangle(out, (x1, ty), (x1 + tw + 4, ty + th + base + 2), BOX_COLOR_BGR, -1)
        cv2.putText(out, label, (x1 + 2, ty + th + 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)
    return out


def natural_key(path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(path))]


def model_sort_key(filename):
    m = re.match(r"yolo(?:v)?(\d+)([nsmlxbct]?)", filename, re.IGNORECASE)
    if not m:
        return (999, 99, filename.lower())
    return (int(m.group(1)), "nsmblxct".find(m.group(2).lower()), filename.lower())


def pretty_model_name(filename):
    """yolov8n.pt -> YOLOv8n.pt, yolo11m.pt -> YOLO11m.pt, rtdetr-l.pt -> RT-DETR-L.pt (display only)."""
    if re.match(r"rt[-_]?detr", filename, re.IGNORECASE):
        return "RT-DETR-" + re.sub(r"^rt[-_]?detr[-_]?", "", filename, flags=re.IGNORECASE).upper().replace(".PT", ".pt")
    return re.sub(r"^yolo", "YOLO", filename, flags=re.IGNORECASE)


# --------------------------------------------------------------------------
# Detection backend (lazy ultralytics import, cached models)
# --------------------------------------------------------------------------
class Detector:
    _cache = {}

    @classmethod
    def detect(cls, model_path, img_bgr, conf):
        try:
            from ultralytics import RTDETR, YOLO
        except ImportError as e:
            raise RuntimeError(
                "Import Error: ultralytics is not installed.\n"
                "Install it with: pip install ultralytics opencv-python") from e
        if not os.path.isfile(model_path):
            raise RuntimeError(f"Model file not found:\n{model_path}")
        model = cls._cache.get(model_path)
        if model is None:
            is_rtdetr = "rtdetr" in os.path.basename(model_path).lower().replace("-", "").replace("_", "")
            model = RTDETR(model_path) if is_rtdetr else YOLO(model_path)
            cls._cache[model_path] = model
        res = model.predict(img_bgr, conf=conf, verbose=False)[0]
        names = res.names
        dets = []
        if res.boxes is not None and len(res.boxes):
            for xyxy, score, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                      res.boxes.cls.cpu().numpy().astype(int)):
                name = str(names.get(c, c) if isinstance(names, dict) else names[c]).capitalize()
                dets.append((*xyxy, float(score), name))
        return dets


class SingleWorker(QThread):
    done = pyqtSignal(object, int)   # annotated image (or None), number of detections
    failed = pyqtSignal(str)

    def __init__(self, model_path, img, conf):
        super().__init__()
        self.model_path, self.img, self.conf = model_path, img, conf

    def run(self):
        try:
            dets = Detector.detect(self.model_path, self.img, self.conf)
            self.done.emit(draw_detections(self.img, dets) if dets else None, len(dets))
        except Exception as e:
            self.failed.emit(str(e))


class FolderWorker(QThread):
    progress = pyqtSignal(int, int, str, object, object)  # idx, total, name, original, annotated/None
    finished_ok = pyqtSignal(bool)                         # True if completed, False if stopped
    failed = pyqtSignal(str)

    def __init__(self, model_path, paths, conf, delay):
        super().__init__()
        self.model_path, self.paths, self.conf, self.delay = model_path, paths, conf, delay
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            for i, path in enumerate(self.paths):
                if self._stop:
                    self.finished_ok.emit(False)
                    return
                img = read_image_bgr(path)
                if img is None:
                    continue
                dets = Detector.detect(self.model_path, img, self.conf)
                ann = draw_detections(img, dets) if dets else None
                self.progress.emit(i, len(self.paths), os.path.basename(path), img, ann)
                end = time.time() + self.delay
                while time.time() < end and not self._stop:
                    self.msleep(50)
            self.finished_ok.emit(not self._stop)
        except Exception as e:
            self.failed.emit(str(e))


# --------------------------------------------------------------------------
# Widgets
# --------------------------------------------------------------------------
class Spinner(QWidget):
    """Small rotating-arc loading indicator."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(22, 22)
        self._angle = 0
        self._timer = QTimer(self, interval=40, timeout=self._tick)
        self.hide()

    def _tick(self):
        self._angle = (self._angle + 30) % 360
        self.update()

    def start(self):
        self.show()
        self._timer.start()

    def stop(self):
        self._timer.stop()
        self.hide()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#2563eb"), 3, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(3, 3, 16, 16, -self._angle * 16, 270 * 16)


class ImageView(QLabel):
    """Image display area that keeps aspect ratio and accepts dropped image files."""
    fileDropped = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAcceptDrops(True)
        self._pixmap = None
        self._placeholder = True

    def set_image(self, pixmap):
        self._pixmap, self._placeholder = pixmap, False
        self._refresh()

    def set_placeholder(self):
        self._placeholder = True
        pm = QPixmap(PLACEHOLDER_PNG)
        self._pixmap = None if pm.isNull() else pm
        self._refresh()

    def _refresh(self):
        if self._pixmap is None:
            self.clear()
            return
        if self._placeholder:
            # native size (as in the demo), only shrunk if the view is smaller
            pm = self._pixmap
            if pm.width() > self.width() or pm.height() > self.height():
                pm = pm.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setPixmap(pm)
        else:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._refresh()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(
                u.toLocalFile().lower().endswith(IMAGE_EXTS) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            path = u.toLocalFile()
            if path.lower().endswith(IMAGE_EXTS):
                self.fileDropped.emit(path)
                break


GUIDE_HTML = f"""
<h2>Fish Detection App User Guide</h2>
<p><b>FishDet-M</b><br>{FOOTER_TEXT.replace('All rights reserved ', '')} All Rights Reserved.</p>
<p>Welcome to the Fish Detection App! Follow these steps to detect fish in your images:</p>
<h3>1. Load an Image or Folder:</h3>
<ul>
<li><b>Load Image:</b> Click 'Load Image' to select a single image file (PNG, JPG, JPEG, BMP, GIF, TIFF) from your computer.</li>
<li><b>Load Folder:</b> Click 'Load Folder' to select a directory. The app will load all supported image files from that folder.</li>
<li><b>Drag and Drop:</b> You can also drag and drop an image file directly onto the main image display area.</li>
</ul>
<h3>2. Select a Model:</h3>
<ul><li>Choose a pre-trained YOLO model from the 'Model' dropdown list. Different models have varying performance characteristics.</li></ul>
<h3>3. Adjust Confidence:</h3>
<ul><li>Use the 'Confidence' slider to set the minimum confidence threshold for detections. Objects detected with a confidence score below this value will not be shown. A higher value means more strict (fewer) detections.</li></ul>
<h3>4. Run Detection:</h3>
<ul>
<li><b>Detect Single Image:</b> Click this button to run detection on the currently displayed image.</li>
<li><b>Run Folder Detection:</b> After loading a folder, use the 'Delay (s)' spin box to set a pause between images. Then, click 'Run Folder Detection' to process all images in the loaded folder sequentially.</li>
<li><b>Stop Folder Detection:</b> Click this to stop an ongoing folder detection process.</li>
<li>A loading spinner will appear during detection. Progress will be shown below the controls.</li>
<li>If no objects are detected in an image, the original image will be shown.</li>
</ul>
<h3>5. Navigate (for folders):</h3>
<ul><li>If you loaded a folder, use the 'Previous' and 'Next' buttons to cycle through the images in the folder manually. These are disabled during folder detection.</li></ul>
<h3>6. Download Result:</h3>
<ul><li>After a successful detection on a single image (or the last image processed in a folder run), click the 'Download Result' button to save the annotated image to your computer.</li></ul>
<h3>Troubleshooting:</h3>
<ul>
<li>If you encounter an "Import Error", ensure you have `ultralytics` and `opencv-python` installed (`pip install ultralytics opencv-python`).</li>
<li>If a model file is not found, verify that the `.pt` model files are in the same directory as the application script (or in the folder given with --models-dir).</li>
<li>For any other issues, an error message will be displayed.</li>
</ul>
<p><b>Contact:</b> {CONTACT_TEXT}</p>
<p>Enjoy detecting fish!</p>
"""


class GuideDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(GUIDE_TITLE)
        self.resize(640, 520)
        lay = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        tb.setHtml(GUIDE_HTML)
        lay.addWidget(tb)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        lay.addWidget(close)


def styled_button(text, bg, fg="white", border=None):
    b = QPushButton(text)
    b.setCursor(Qt.PointingHandCursor)
    border_css = f"border: 1px solid {border};" if border else "border: none;"
    light = QColor(bg).lightness() > 200
    disabled_bg = "#eef0f3" if light else QColor(bg).lighter(135).name()
    disabled_fg = "#a1a7b0" if light else "#f3f4f6"
    b.setStyleSheet(f"""
        QPushButton {{ background: {bg}; color: {fg}; {border_css} border-radius: 3px;
                       padding: 6px 14px; }}
        QPushButton:hover {{ background: {QColor(bg).darker(110).name()}; }}
        QPushButton:disabled {{ background: {disabled_bg}; color: {disabled_fg}; }}
    """)
    return b


class FishDetApp(QWidget):
    def __init__(self, models_dir):
        super().__init__()
        self.models_dir = models_dir
        self.image_paths = []       # images of the loaded folder
        self.index = -1             # current position in image_paths
        self.current_path = None    # currently displayed image
        self.current_img = None     # BGR array of current image
        self.result_img = None      # last annotated result
        self.worker = None

        self.setWindowTitle(APP_TITLE)
        self.setWindowIcon(app_icon())
        self.resize(900, 760)
        self.setStyleSheet(BASE_QSS)
        self._build_ui()
        self.populate_models()
        self.view.set_placeholder()
        self.update_controls()

    # ---------------- UI -----------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 8)

        self.view = ImageView()
        self.view.fileDropped.connect(self.load_image_path)
        root.addWidget(self.view, 1)

        # Model + confidence
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(240)
        self.model_combo.setMaxVisibleItems(10)
        row1.addWidget(self.model_combo, 1)
        row1.addSpacing(20)
        row1.addWidget(QLabel("Confidence:"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 100)
        self.conf_slider.setValue(50)
        self.conf_slider.setStyleSheet("""
            QSlider::groove:horizontal { height: 4px; background: #d1d5db; border-radius: 2px; }
            QSlider::sub-page:horizontal { background: #16a34a; border-radius: 2px; }
            QSlider::handle:horizontal { background: white; border: 2px solid #374151;
                                         width: 10px; margin: -5px 0; border-radius: 6px; }""")
        self.conf_label = QLabel("50%")
        self.conf_label.setMinimumWidth(36)
        self.conf_slider.valueChanged.connect(lambda v: self.conf_label.setText(f"{v}%"))
        row1.addWidget(self.conf_slider, 1)
        row1.addWidget(self.conf_label)
        root.addLayout(row1)

        # Load / guide
        row2 = QHBoxLayout()
        self.btn_load_img = styled_button("Load Image", "#22c55e")
        self.btn_load_dir = styled_button("Load Folder", "#3b82f6")
        self.btn_guide = styled_button("User Guide", "#6b7280")
        self.btn_load_img.clicked.connect(self.load_image_dialog)
        self.btn_load_dir.clicked.connect(self.load_folder_dialog)
        self.btn_guide.clicked.connect(lambda: GuideDialog(self).exec_())
        row2.addWidget(self.btn_load_img)
        row2.addWidget(self.btn_load_dir)
        row2.addStretch(1)
        row2.addWidget(self.btn_guide)
        root.addLayout(row2)

        # Navigation / detect / download
        row3 = QHBoxLayout()
        self.btn_prev = styled_button("Previous", "#e5e7eb", fg="#374151")
        self.btn_next = styled_button("Next", "#e5e7eb", fg="#374151")
        self.btn_prev.clicked.connect(lambda: self.step(-1))
        self.btn_next.clicked.connect(lambda: self.step(1))
        self.btn_detect = styled_button("Detect Single Image", "#2563eb")
        self.btn_detect.clicked.connect(self.detect_single)
        self.btn_download = styled_button("Download Result", "#ffffff", fg="#2563eb", border="#2563eb")
        self.btn_download.clicked.connect(self.download_result)
        self.btn_download.hide()
        row3.addWidget(self.btn_prev)
        row3.addWidget(self.btn_next)
        row3.addStretch(1)
        row3.addWidget(self.btn_detect)
        row3.addWidget(self.btn_download)
        root.addLayout(row3)

        # Delay / folder run / stop
        row4 = QHBoxLayout()
        row4.addWidget(QLabel("Delay (s) per image:"))
        row4.addSpacing(30)
        self.delay_spin = QSpinBox()
        self.delay_spin.setRange(0, 60)
        self.delay_spin.setValue(1)
        self.delay_spin.setMinimumWidth(200)
        row4.addWidget(self.delay_spin)
        row4.addStretch(1)
        self.btn_run_dir = styled_button("Run Folder Detection", "#e11d48")
        self.btn_stop_dir = styled_button("Stop Folder Detection", "#f59e0b")
        for b in (self.btn_run_dir, self.btn_stop_dir):
            b.setMinimumWidth(150)
        self.btn_run_dir.clicked.connect(self.run_folder)
        self.btn_stop_dir.clicked.connect(self.stop_folder)
        row4.addWidget(self.btn_run_dir)
        row4.addWidget(self.btn_stop_dir)
        root.addLayout(row4)

        # Status + spinner
        status_row = QHBoxLayout()
        status_row.addStretch(1)
        self.spinner = Spinner()
        status_row.addWidget(self.spinner)
        self.status = QLabel("Ready.")
        status_row.addWidget(self.status)
        status_row.addStretch(1)
        root.addSpacing(4)
        root.addLayout(status_row)

        footer = QLabel(FOOTER_TEXT)
        footer.setAlignment(Qt.AlignCenter)
        footer.setStyleSheet("color: #6b7280; font-size: 9pt; padding-top: 10px;")
        root.addWidget(footer)

    def populate_models(self):
        self.model_combo.clear()
        files = []  # *.pt in the models folder and its subfolders (e.g. yolov8/, yolo12/, rtdetr/)
        if os.path.isdir(self.models_dir):
            for root, _, names in os.walk(self.models_dir):
                files += [os.path.join(root, f) for f in names if f.lower().endswith(".pt")]
            files.sort(key=lambda p: model_sort_key(os.path.basename(p)))
        for path in files:
            self.model_combo.addItem(pretty_model_name(os.path.basename(path)), path)
        if not files:
            self.model_combo.addItem("(no .pt models found)", None)

    # ---------------- state -----------------
    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def folder_running(self):
        return isinstance(self.worker, FolderWorker) and self.worker.isRunning()

    def update_controls(self):
        busy = self.busy()
        folder = len(self.image_paths) > 0
        for w in (self.btn_load_img, self.btn_load_dir, self.model_combo, self.conf_slider,
                  self.delay_spin):
            w.setEnabled(not busy)
        self.btn_detect.setEnabled(not busy and self.current_img is not None)
        self.btn_prev.setEnabled(not busy and folder and self.index > 0)
        self.btn_next.setEnabled(not busy and folder and self.index < len(self.image_paths) - 1)
        self.btn_run_dir.setEnabled(not busy and folder)
        self.btn_stop_dir.setEnabled(self.folder_running())
        self.btn_download.setVisible(self.result_img is not None)
        self.btn_download.setEnabled(not busy)

    def set_status(self, text):
        self.status.setText(text)

    # ---------------- loading -----------------
    def load_image_dialog(self):
        pattern = " ".join("*" + e for e in IMAGE_EXTS)
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", f"Images ({pattern})")
        if path:
            self.image_paths, self.index = [], -1
            self.load_image_path(path, from_folder=False)

    def load_image_path(self, path, from_folder=False):
        if self.busy():
            return
        img = read_image_bgr(path)
        if img is None:
            QMessageBox.warning(self, APP_TITLE, f"Could not read image:\n{path}")
            return
        if not from_folder:
            self.image_paths, self.index = [], -1
        self.current_path, self.current_img, self.result_img = path, img, None
        self.view.set_image(bgr_to_qpixmap(img))
        self.set_status("Ready.")
        self.update_controls()

    def load_folder_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if not folder:
            return
        paths = sorted((os.path.join(folder, f) for f in os.listdir(folder)
                        if f.lower().endswith(IMAGE_EXTS)), key=natural_key)
        if not paths:
            QMessageBox.information(self, APP_TITLE, "No supported image files found in that folder.")
            return
        self.image_paths, self.index = paths, 0
        self.load_image_path(paths[0], from_folder=True)
        self.set_status(f"Loaded {len(paths)} images from folder.")

    def step(self, delta):
        new = self.index + delta
        if 0 <= new < len(self.image_paths):
            self.index = new
            self.load_image_path(self.image_paths[new], from_folder=True)
            self.set_status(f"Image {new + 1} of {len(self.image_paths)}: "
                            f"{os.path.basename(self.image_paths[new])}")

    # ---------------- detection -----------------
    def selected_model(self):
        path = self.model_combo.currentData()
        if not path:
            QMessageBox.warning(self, APP_TITLE,
                                f"No model files (.pt) were found in:\n{self.models_dir}")
        return path

    def detect_single(self):
        if self.current_img is None or self.busy():
            return
        model = self.selected_model()
        if not model:
            return
        self.worker = SingleWorker(model, self.current_img, self.conf_slider.value() / 100)
        self.worker.done.connect(self._single_done)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._worker_finished)
        self.result_img = None
        self.set_status("Detecting single image...")
        self.spinner.start()
        self.worker.start()
        self.update_controls()

    def _single_done(self, annotated, n):
        if annotated is None:
            self.view.set_image(bgr_to_qpixmap(self.current_img))
            self.set_status("Detection complete. No fish detected.")
        else:
            self.result_img = annotated
            self.view.set_image(bgr_to_qpixmap(annotated))
            self.set_status("Detection complete.")

    def run_folder(self):
        if not self.image_paths or self.busy():
            return
        model = self.selected_model()
        if not model:
            return
        self.worker = FolderWorker(model, list(self.image_paths), self.conf_slider.value() / 100,
                                   self.delay_spin.value())
        self.worker.progress.connect(self._folder_progress)
        self.worker.finished_ok.connect(self._folder_done)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._worker_finished)
        self.result_img = None
        self.set_status("Starting folder detection...")
        self.spinner.start()
        self.worker.start()
        self.update_controls()

    def _folder_progress(self, i, total, name, original, annotated):
        self.index = i
        self.current_path, self.current_img = self.image_paths[i], original
        if annotated is not None:
            self.result_img = annotated
        self.view.set_image(bgr_to_qpixmap(annotated if annotated is not None else original))
        self.set_status(f"Processing image {i + 1} of {total}: {name}")

    def _folder_done(self, completed):
        self.set_status("Folder detection complete." if completed else "Folder detection stopped.")

    def stop_folder(self):
        if self.folder_running():
            self.worker.stop()
            self.set_status("Stopping folder detection...")

    def _failed(self, msg):
        self.set_status("Error.")
        QMessageBox.critical(self, APP_TITLE, msg)

    def _worker_finished(self):
        self.spinner.stop()
        self.update_controls()

    def download_result(self):
        if self.result_img is None:
            return
        base = os.path.splitext(os.path.basename(self.current_path or "result"))[0]
        path, _ = QFileDialog.getSaveFileName(self, "Save Result", f"detected_{base}.png",
                                              "PNG (*.png);;JPEG (*.jpg *.jpeg)")
        if not path:
            return
        ext = os.path.splitext(path)[1] or ".png"
        ok, buf = cv2.imencode(ext, self.result_img)
        if ok:
            buf.tofile(path if os.path.splitext(path)[1] else path + ext)
            self.set_status(f"Saved result to {os.path.basename(path)}")
        else:
            QMessageBox.warning(self, APP_TITLE, "Could not save the result image.")

    def closeEvent(self, e):
        if self.folder_running():
            self.worker.stop()
            self.worker.wait(3000)
        super().closeEvent(e)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=APP_TITLE)
    ap.add_argument("--models-dir", default=os.environ.get("FISHDET_MODELS_DIR", here),
                    help="Folder containing YOLO .pt weights (default: this script's folder)")
    args, qt_args = ap.parse_known_args()

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication([sys.argv[0]] + qt_args)
    app.setStyle("Fusion")  # neutral base so BASE_QSS looks identical on Windows and Linux
    app.setFont(QFont("Segoe UI", 10))
    win = FishDetApp(args.models_dir)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
