from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
)


class SliderRow(QFrame):
    value_changed = Signal(str, float)

    def __init__(self, key: str, spec: tuple, parent=None):
        super().__init__(parent)
        self.key = key
        self.min_v, self.max_v, self.step, self.title, self.unit = spec
        self.setObjectName("sliderRow")
        self.setFixedHeight(52)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(3)

        header = QHBoxLayout()
        self.label = QLabel(self.title)
        self.label.setObjectName("sliderLabel")
        self.value_label = QLabel("")
        self.value_label.setObjectName("sliderValue")
        header.addWidget(self.label)
        header.addStretch()
        header.addWidget(self.value_label)
        layout.addLayout(header)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setObjectName("xraySlider")
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._on_slider)
        layout.addWidget(self.slider)

    def _on_slider(self, raw: int) -> None:
        t = raw / 1000.0
        val = self.min_v + t * (self.max_v - self.min_v)
        val = round(val / self.step) * self.step
        self.value_label.setText(f"{val:+.2f}{self.unit}" if self.key.startswith("pos_") else f"{val:.2f}{self.unit}")
        self.value_changed.emit(self.key, float(val))

    def set_value(self, val: float) -> None:
        t = (float(val) - self.min_v) / max(1e-9, self.max_v - self.min_v)
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(max(0.0, min(1.0, t)) * 1000)))
        self.slider.blockSignals(False)
        self._on_slider(self.slider.value())


class LayerToggle(QFrame):
    toggled = Signal(str, bool)

    def __init__(self, key: str, title: str, subtitle: str, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("layerRow")
        self.setFixedHeight(46)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 4, 12, 4)
        layout.setSpacing(10)

        self.checkbox = QCheckBox()
        self.checkbox.setObjectName("layerCheck")
        self.checkbox.stateChanged.connect(lambda state: self.toggled.emit(self.key, state == Qt.Checked))

        text = QVBoxLayout()
        text.setSpacing(0)
        title_lbl = QLabel(title)
        title_lbl.setObjectName("layerTitle")
        sub_lbl = QLabel(subtitle)
        sub_lbl.setObjectName("layerSubtitle")
        text.addWidget(title_lbl)
        text.addWidget(sub_lbl)

        layout.addWidget(self.checkbox)
        layout.addLayout(text)
        layout.addStretch()

    def set_checked(self, checked: bool) -> None:
        self.checkbox.blockSignals(True)
        self.checkbox.setChecked(bool(checked))
        self.checkbox.blockSignals(False)


class ModeSwitch(QFrame):
    mode_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("modeSwitch")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self.xray_btn = QPushButton("X-RAY")
        self.xray_btn.setObjectName("modeButton")
        self.xray_btn.setCheckable(True)
        self.solid_btn = QPushButton("SOLID")
        self.solid_btn.setObjectName("modeButton")
        self.solid_btn.setCheckable(True)

        group = QButtonGroup(self)
        group.setExclusive(True)
        group.addButton(self.xray_btn)
        group.addButton(self.solid_btn)
        self.xray_btn.clicked.connect(lambda: self.mode_changed.emit("xray"))
        self.solid_btn.clicked.connect(lambda: self.mode_changed.emit("solid"))

        layout.addWidget(self.xray_btn)
        layout.addWidget(self.solid_btn)
        self.set_mode("xray")

    def set_mode(self, mode: str) -> None:
        self.xray_btn.setChecked(mode == "xray")
        self.solid_btn.setChecked(mode == "solid")
