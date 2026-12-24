from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from config.settings import Settings
from core.camera import Camera
from ui.controls import LayerToggle, ModeSwitch, SliderRow
from ui.worker import CaptureWorker

LAYER_INFO = (
    ("skull", "Skull", "3D cranium, orbits, nose & cheekbones"),
    ("jaw", "Jaw", "Hinged mandible driven by mouth opening"),
    ("teeth", "Teeth", "Upper & lower dental arches"),
    ("brain", "Brain", "3D hemispheres, gyri, cerebellum & stem"),
    ("eyes", "Eyes", "Globes, irises & optic nerves"),
    ("muscles", "Muscles", "Estimated facial fiber groups"),
    ("hand_bones", "Hand Bones", "27-bone carpal & phalangeal skeleton"),
    ("full_body", "Full Body", "Pose skeleton + estimated ribs, spine & pelvis"),
)

STYLESHEET = """
QMainWindow, QWidget#root {
    background: #07090d;
    color: #dce9f4;
    font-family: "Segoe UI", "Arial", sans-serif;
    font-size: 12px;
}
QFrame#header {
    background: #0c1017;
    border-bottom: 1px solid #1c2c3c;
}
QLabel#brandBadge {
    background: #12283a;
    border: 1px solid #3d8fc0;
    border-radius: 8px;
    color: #8fe0ff;
    font-weight: 700;
    font-size: 18px;
    padding: 4px 10px;
}
QLabel#appTitle {
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 2px;
    color: #eaf6ff;
}
QLabel#appSubtitle {
    font-size: 10px;
    letter-spacing: 1.4px;
    color: #6e8ba3;
}
QLabel#statusPill {
    border: 1px solid #2b4357;
    border-radius: 12px;
    padding: 5px 14px;
    color: #8fb0c7;
    background: #121b25;
    font-weight: 600;
    letter-spacing: 1px;
}
QLabel#statusPillLive {
    border: 1px solid #3fa9dd;
    border-radius: 12px;
    padding: 5px 14px;
    color: #9ee7ff;
    background: #102b3d;
    font-weight: 600;
    letter-spacing: 1px;
}
QLabel#disclaimerChip {
    border: 1px solid #253544;
    border-radius: 6px;
    padding: 5px 10px;
    color: #7f9bb0;
    background: #10161e;
    font-size: 10px;
}
QFrame#previewPanel {
    background: #05070b;
    border: 1px solid #1d2d3d;
    border-radius: 10px;
}
QLabel#preview {
    background: #05070b;
    border-radius: 10px;
}
QLabel#placeholder {
    color: #66879f;
    font-size: 15px;
    letter-spacing: 1px;
}
QLabel#placeholderHint {
    color: #48647a;
    font-size: 11px;
}
QLabel#errorBanner {
    background: #2b141a;
    border: 1px solid #8a3c4d;
    border-radius: 6px;
    color: #ffb9c4;
    padding: 8px 12px;
}
QFrame#controlBar, QFrame#panel {
    background: #111720;
    border: 1px solid #1d2b39;
    border-radius: 9px;
}
QLabel#panelTitle {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    color: #87c9ec;
    padding: 2px 0;
}
QLabel#metaLabel {
    color: #6f8ca3;
    font-size: 11px;
}
QComboBox {
    background: #18222e;
    border: 1px solid #2b4054;
    border-radius: 6px;
    color: #d6e9f6;
    padding: 7px 10px;
    min-width: 190px;
}
QComboBox::drop-down { border: 0; }
QComboBox QAbstractItemView {
    background: #141d28;
    color: #d6e9f6;
    border: 1px solid #2b4054;
    selection-background-color: #235274;
}
QPushButton {
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 600;
    letter-spacing: 0.5px;
}
QPushButton#startBtn {
    background: #2287bd;
    border: 1px solid #49b6eb;
    color: #f2fbff;
}
QPushButton#startBtn:hover { background: #2a9cd6; }
QPushButton#startBtn:disabled { background: #1a2c38; border: 1px solid #253b4b; color: #567285; }
QPushButton#stopBtn {
    background: #291820;
    border: 1px solid #7d3a4c;
    color: #ffc2ce;
}
QPushButton#stopBtn:hover { background: #3c202b; }
QPushButton#stopBtn:disabled { background: #1a1d22; border: 1px solid #2a3038; color: #55606b; }
QPushButton#resetBtn {
    background: #162331;
    border: 1px solid #33556f;
    color: #b8dcf2;
}
QPushButton#resetBtn:hover { background: #1d3245; }
QPushButton#mirrorBtn {
    background: #16212c;
    border: 1px solid #2a4156;
    color: #a4c6dc;
    padding: 8px 12px;
}
QPushButton#mirrorBtn:checked {
    background: #1a3a50;
    border: 1px solid #4caee0;
    color: #9ee7ff;
}
QFrame#modeSwitch {
    background: #0c131b;
    border: 1px solid #24374a;
    border-radius: 7px;
}
QPushButton#modeButton {
    background: transparent;
    border: 1px solid transparent;
    color: #6e8ba3;
    padding: 8px 6px;
    letter-spacing: 1.2px;
}
QPushButton#modeButton:checked {
    background: #1b425d;
    border: 1px solid #4bb3e8;
    color: #b6ecff;
}
QFrame#layerRow {
    background: #141d27;
    border: 1px solid #1f2f3f;
    border-radius: 6px;
    margin: 1px;
}
QLabel#layerTitle { font-size: 12px; font-weight: 600; color: #d5e7f4; }
QLabel#layerSubtitle { font-size: 10px; color: #68849b; }
QCheckBox#layerCheck::indicator {
    width: 18px; height: 18px;
    border: 1px solid #3b5b74;
    border-radius: 4px;
    background: #101821;
}
QCheckBox#layerCheck::indicator:checked {
    background: #43aee4;
    border: 1px solid #8fe0ff;
    image: none;
}
QFrame#sliderRow {
    background: transparent;
    border: none;
}
QLabel#sliderLabel { color: #b7d1e4; font-size: 11px; }
QLabel#sliderValue { color: #7fd8ff; font-size: 11px; font-weight: 600; min-width: 58px; alignment: right; }
QSlider#xraySlider {
    background: transparent;
    height: 14px;
}
QSlider#xraySlider::groove:horizontal {
    height: 4px;
    background: #1e2d3c;
    border-radius: 2px;
}
QSlider#xraySlider::sub-page:horizontal {
    background: #4caee0;
    border-radius: 2px;
}
QSlider#xraySlider::handle:horizontal {
    width: 12px;
    height: 12px;
    margin: -4px 0;
    background: #9ee7ff;
    border: 1px solid #d9f6ff;
    border-radius: 6px;
}
QScrollArea#sideScroll {
    background: transparent;
    border: none;
}
QWidget#sideWidget { background: transparent; }
QLabel#footer {
    color: #567287;
    font-size: 10px;
    padding: 2px 4px;
}
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = Settings.load()
        self.setWindowTitle("X-Ray Mirror — Simulated Anatomical Visualization")
        self.setMinimumSize(1060, 700)
        self.resize(1320, 840)
        self.setStyleSheet(STYLESHEET)

        self.worker = CaptureWorker(self.settings)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.status_changed.connect(self._on_status)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.camera_started.connect(lambda: self._set_camera_state(True))
        self.worker.camera_stopped.connect(lambda: self._set_camera_state(False))

        self._build_ui()
        self._populate_cameras()
        self._apply_settings_to_ui()
        self.worker.start()
        self.statusBar().showMessage("Standby — all processing runs locally on this computer")

    def _build_ui(self) -> None:
        self.sliders: dict[str, SliderRow] = {}
        self.layer_toggles: dict[str, LayerToggle] = {}
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(16, 14, 16, 10)
        main.setSpacing(12)

        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(66)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(16, 8, 16, 8)
        badge = QLabel("XR")
        badge.setObjectName("brandBadge")
        badge.setFixedWidth(48)
        badge.setAlignment(Qt.AlignCenter)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        t1 = QLabel("X-RAY MIRROR")
        t1.setObjectName("appTitle")
        t2 = QLabel("REAL-TIME SIMULATED ANATOMICAL VISUALIZATION")
        t2.setObjectName("appSubtitle")
        titles.addWidget(t1)
        titles.addWidget(t2)
        self.status_pill = QLabel("STANDBY")
        self.status_pill.setObjectName("statusPill")
        self.status_pill.setAlignment(Qt.AlignCenter)
        chip = QLabel("SIMULATION ONLY  •  NOT MEDICAL IMAGING")
        chip.setObjectName("disclaimerChip")
        hl.addWidget(badge)
        hl.addSpacing(12)
        hl.addLayout(titles)
        hl.addStretch()
        hl.addWidget(chip)
        hl.addSpacing(10)
        hl.addWidget(self.status_pill)
        main.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(14)

        left = QVBoxLayout()
        left.setSpacing(10)

        self.preview_panel = QFrame()
        self.preview_panel.setObjectName("previewPanel")
        pl = QVBoxLayout(self.preview_panel)
        pl.setContentsMargins(6, 6, 6, 6)
        self.preview = QLabel()
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview.setMinimumHeight(340)
        self.placeholder = QLabel()
        self.placeholder.setObjectName("placeholder")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setText(
            "CAMERA OFFLINE\n"
            "<span style='font-size:11px;color:#48647a'>Select a camera and press Start Camera to begin</span>"
        )
        pl.addWidget(self.preview)
        pl.addWidget(self.placeholder)
        self.error_banner = QLabel()
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.hide()
        pl.addWidget(self.error_banner)
        left.addWidget(self.preview_panel, stretch=1)

        bar = QFrame()
        bar.setObjectName("controlBar")
        bar.setFixedHeight(60)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 8, 12, 8)
        bl.setSpacing(8)
        self.camera_combo = QComboBox()
        self.start_btn = QPushButton("Start Camera")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self._start_camera)
        self.stop_btn = QPushButton("Stop Camera")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_camera)
        self.mirror_btn = QPushButton("Mirror")
        self.mirror_btn.setObjectName("mirrorBtn")
        self.mirror_btn.setCheckable(True)
        self.mirror_btn.clicked.connect(self._on_mirror)
        self.meta_label = QLabel("FPS --  •  FACE --  •  HAND --")
        self.meta_label.setObjectName("metaLabel")
        bl.addWidget(self.camera_combo)
        bl.addWidget(self.start_btn)
        bl.addWidget(self.stop_btn)
        bl.addWidget(self.mirror_btn)
        bl.addStretch()
        bl.addWidget(self.meta_label)
        left.addWidget(bar)

        body.addLayout(left, stretch=1)

        scroll = QScrollArea()
        scroll.setObjectName("sideScroll")
        scroll.setWidgetResizable(True)
        side = QWidget()
        side.setObjectName("sideWidget")
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 4, 0)
        sl.setSpacing(10)

        sl.addWidget(self._make_panel("VIEWING MODE", self._build_mode_panel()))
        sl.addWidget(self._make_panel("ANATOMICAL LAYERS", self._build_layers_panel()))
        sl.addWidget(self._make_panel("ADVANCED CONTROLS", self._build_controls_panel()))
        sl.addStretch()
        scroll.setWidget(side)
        scroll.setFixedWidth(356)
        body.addWidget(scroll)

        main.addLayout(body)

        footer = QLabel(
            "100% local processing — no camera footage leaves this computer. "
            "Simulated visualization using computer vision and anatomical overlays; "
            "cannot see through skin or produce medical X-ray images."
        )
        footer.setObjectName("footer")
        footer.setWordWrap(True)
        main.addWidget(footer)

    def _make_panel(self, title: str, content: QWidget) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)
        lbl = QLabel(title)
        lbl.setObjectName("panelTitle")
        lay.addWidget(lbl)
        lay.addWidget(content)
        return panel

    def _build_mode_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.mode_switch = ModeSwitch()
        self.mode_switch.mode_changed.connect(self._on_mode)
        desc = QLabel("X-Ray blends translucent anatomy with live video; Solid renders opaque anatomical structures.")
        desc.setObjectName("metaLabel")
        desc.setWordWrap(True)
        lay.addWidget(self.mode_switch)
        lay.addWidget(desc)
        return w

    def _build_layers_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        for key, title, subtitle in LAYER_INFO:
            row = LayerToggle(key, title, subtitle)
            row.toggled.connect(self._on_layer)
            self.layer_toggles[key] = row
            lay.addWidget(row)
        return w

    def _build_controls_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        for key, spec in Settings.SLIDER_SPECS.items():
            row = SliderRow(key, spec)
            row.value_changed.connect(self._on_slider)
            self.sliders[key] = row
            lay.addWidget(row)
        reset = QPushButton("Reset All Settings")
        reset.setObjectName("resetBtn")
        reset.clicked.connect(self._reset_settings)
        lay.addSpacing(6)
        lay.addWidget(reset)
        return w

    def _populate_cameras(self) -> None:
        cams = Camera.list_cameras()
        self.camera_combo.clear()
        if not cams:
            self.camera_combo.addItem("No camera detected", -1)
            self.meta_label.setText("No camera detected — check Windows camera permissions")
        else:
            for c in cams:
                self.camera_combo.addItem(c["label"], c["index"])
            idx = self.settings.camera_index
            pos = next((i for i, c in enumerate(cams) if c["index"] == idx), 0)
            self.camera_combo.setCurrentIndex(pos)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)

    def _apply_settings_to_ui(self) -> None:
        self.mode_switch.set_mode(self.settings.mode)
        for key, row in self.layer_toggles.items():
            row.set_checked(self.settings.layers.get(key, False))
        for key, row in self.sliders.items():
            row.set_value(getattr(self.settings, key))
        self.mirror_btn.setChecked(self.settings.mirror)

    def _schedule_save(self) -> None:
        QTimer.singleShot(500, self.settings.save)

    def _push_settings(self) -> None:
        self.worker.set_settings(self.settings)
        self._schedule_save()

    def _on_mode(self, mode: str) -> None:
        self.settings.mode = mode
        self._push_settings()

    def _on_layer(self, key: str, checked: bool) -> None:
        self.settings.layers[key] = checked
        self._push_settings()

    def _on_slider(self, key: str, value: float) -> None:
        if hasattr(self.settings, key):
            setattr(self.settings, key, value)
            self._push_settings()

    def _on_mirror(self, checked: bool) -> None:
        self.settings.mirror = checked
        self._push_settings()

    def _on_camera_changed(self, index: int) -> None:
        cam_idx = self.camera_combo.currentData()
        if cam_idx is not None and cam_idx >= 0:
            self.settings.camera_index = int(cam_idx)
            self._push_settings()

    def _reset_settings(self) -> None:
        cam_idx = self.settings.camera_index
        self.settings = Settings(camera_index=cam_idx)
        self._apply_settings_to_ui()
        self._push_settings()
        self.statusBar().showMessage("Settings restored to defaults")

    def _start_camera(self) -> None:
        cam_idx = self.camera_combo.currentData()
        if cam_idx is None or cam_idx < 0:
            self._on_error("No camera available. Connect a webcam and allow camera access in Windows settings.")
            return
        self.error_banner.hide()
        self.settings.camera_index = int(cam_idx)
        self._push_settings()
        self.statusBar().showMessage("Starting camera and loading tracking models...")
        self.worker.request_start(int(cam_idx))

    def _stop_camera(self) -> None:
        self.worker.request_stop()

    def _set_camera_state(self, active: bool) -> None:
        self.start_btn.setEnabled(not active)
        self.stop_btn.setEnabled(active)
        self.status_pill.setText("LIVE" if active else "STANDBY")
        self.status_pill.setObjectName("statusPillLive" if active else "statusPill")
        self.status_pill.style().unpolish(self.status_pill)
        self.status_pill.style().polish(self.status_pill)
        if not active:
            self.placeholder.show()
            self.meta_label.setText("FPS --  •  FACE --  •  HAND --")

    def _on_frame(self, qimg, fps: float, face: bool, hands: int, yaw: float, pitch: float,
                  pose: bool = False, jaw: float = 0.0) -> None:
        self.placeholder.hide()
        self.preview.setPixmap(QPixmap.fromImage(
            qimg.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.FastTransformation)
        ))
        parts = [f"FPS {fps:.0f}", f"FACE {'LOCK' if face else 'SEARCH'}"]
        if face:
            parts.append(f"JAW {jaw * 100:.0f}%")
        parts.append(f"HAND {hands}")
        if self.settings.layers.get("full_body", False):
            parts.append(f"POSE {'LOCK' if pose else 'SEARCH'}")
        self.meta_label.setText("  •  ".join(parts))

    def _on_status(self, text: str) -> None:
        self.statusBar().showMessage(text)

    def _on_error(self, text: str) -> None:
        self.error_banner.setText(text)
        self.error_banner.show()
        self.statusBar().showMessage(text)
        QTimer.singleShot(12000, self.error_banner.hide)

    def closeEvent(self, event) -> None:
        self.settings.save()
        self.worker.stop_worker()
        super().closeEvent(event)
