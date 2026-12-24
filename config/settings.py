from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
USER_SETTINGS_FILE = CONFIG_DIR / "user_settings.json"
SETTINGS_VERSION = 2


@dataclass
class Settings:
    version: int = SETTINGS_VERSION
    mode: str = "xray"
    layers: dict[str, bool] = field(
        default_factory=lambda: {
            "skull": True,
            "brain": True,
            "muscles": True,
            "eyes": True,
            "jaw": True,
            "teeth": True,
            "hand_bones": True,
            "full_body": False,
        }
    )
    brightness: float = 1.0
    transparency: float = 0.72
    overlay_size: float = 1.0
    width: float = 1.0
    height: float = 1.0
    depth_effect: float = 0.65
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = 0.0
    edge_feather: float = 0.20
    reveal_intensity: float = 0.7
    camera_index: int = 0
    mirror: bool = True
    target_fps: int = 20

    LAYER_KEYS = (
        "skull",
        "brain",
        "muscles",
        "eyes",
        "jaw",
        "teeth",
        "hand_bones",
        "full_body",
    )

    SLIDER_SPECS = {
        "brightness": (0.3, 2.0, 0.01, "Brightness", "x"),
        "transparency": (0.05, 1.0, 0.01, "Transparency", ""),
        "overlay_size": (0.5, 1.8, 0.01, "Overlay Size", "x"),
        "width": (0.6, 1.6, 0.01, "Width", "x"),
        "height": (0.6, 1.6, 0.01, "Height", "x"),
        "depth_effect": (0.0, 1.0, 0.01, "Depth Effect", ""),
        "pos_x": (-1.0, 1.0, 0.01, "Left / Right", ""),
        "pos_y": (-1.0, 1.0, 0.01, "Up / Down", ""),
        "pos_z": (-1.0, 1.0, 0.01, "Forward / Back", ""),
        "edge_feather": (0.0, 1.0, 0.01, "Edge Feather", ""),
        "reveal_intensity": (0.0, 1.0, 0.01, "Reveal Intensity", ""),
    }

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        s = cls()
        if data.get("version", SETTINGS_VERSION) != SETTINGS_VERSION:
            return s
        valid_keys = {f.name for f in fields(s)}
        for key, value in data.items():
            if key == "layers" and isinstance(value, dict):
                for layer_key in cls.LAYER_KEYS:
                    if layer_key in value:
                        s.layers[layer_key] = bool(value[layer_key])
            elif key in valid_keys:
                try:
                    current = getattr(s, key)
                    if isinstance(current, bool):
                        setattr(s, key, bool(value))
                    elif isinstance(current, int):
                        setattr(s, key, int(value))
                    elif isinstance(current, float):
                        setattr(s, key, float(value))
                    elif isinstance(current, str) and value in ("xray", "solid"):
                        setattr(s, key, value)
                except (TypeError, ValueError):
                    continue
        return s

    @classmethod
    def load(cls) -> "Settings":
        if USER_SETTINGS_FILE.exists():
            try:
                return cls.from_dict(json.loads(USER_SETTINGS_FILE.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
        return cls()

    def save(self) -> None:
        try:
            USER_SETTINGS_FILE.write_text(
                json.dumps(self.to_dict(), indent=2), encoding="utf-8"
            )
        except OSError:
            pass
