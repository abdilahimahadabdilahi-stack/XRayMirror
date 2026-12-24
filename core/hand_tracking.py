from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions, vision

MODEL_DIR = Path(__file__).resolve().parent.parent / "assets" / "models"
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"

FINGER_CHAINS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)
PALM_CONTOUR = (0, 1, 2, 3, 4, 8, 12, 16, 20, 17, 13, 9, 5)


@dataclass
class HandState:
    landmarks: np.ndarray
    handedness: str


def _to_mp_image(rgb: np.ndarray) -> Image:
    data = np.ascontiguousarray(rgb, dtype=np.uint8)
    try:
        return Image(image_format=ImageFormat.SRGB, data=data)
    except TypeError:
        return Image(ImageFormat.SRGB, data)


class HandTracker:
    def __init__(self, model_path: Path | str | None = None):
        path = Path(model_path) if model_path else HAND_MODEL
        if not path.exists():
            raise FileNotFoundError(f"Hand landmarker model not found: {path}")
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._prev: list[np.ndarray] = []

    def detect(self, rgb: np.ndarray) -> list[HandState]:
        h, w = rgb.shape[:2]
        result = self._landmarker.detect(_to_mp_image(rgb))
        if not result.hand_landmarks:
            self._prev = []
            return []

        hands: list[HandState] = []
        for idx, lm in enumerate(result.hand_landmarks):
            raw = np.array(
                [[p.x, p.y, getattr(p, "z", 0.0)] for p in lm], dtype=np.float32
            )
            if idx < len(self._prev) and self._prev[idx].shape == raw.shape:
                raw = 0.45 * raw + 0.55 * self._prev[idx]
            handedness = "Unknown"
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness = getattr(cat, "category_name", "Unknown") or "Unknown"
            hands.append(HandState(landmarks=raw, handedness=handedness))
        self._prev = [h.landmarks.copy() for h in hands]
        return hands

    def reset(self) -> None:
        self._prev = []

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass
