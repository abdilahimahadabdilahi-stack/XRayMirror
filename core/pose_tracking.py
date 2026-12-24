from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions, vision

MODEL_DIR = Path(__file__).resolve().parent.parent / "assets" / "models"
POSE_MODEL = MODEL_DIR / "pose_landmarker_full.task"


@dataclass
class PoseState:
    landmarks: np.ndarray
    visibility: np.ndarray


def _to_mp_image(rgb: np.ndarray) -> Image:
    data = np.ascontiguousarray(rgb, dtype=np.uint8)
    try:
        return Image(image_format=ImageFormat.SRGB, data=data)
    except TypeError:
        return Image(ImageFormat.SRGB, data)


class PoseTracker:
    def __init__(self, model_path: Path | str | None = None):
        path = Path(model_path) if model_path else POSE_MODEL
        if not path.exists():
            raise FileNotFoundError(f"Pose landmarker model not found: {path}")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._prev: np.ndarray | None = None

    def detect(self, rgb: np.ndarray) -> PoseState | None:
        result = self._landmarker.detect(_to_mp_image(rgb))
        if not result.pose_landmarks:
            self._prev = None
            return None
        raw = np.array(
            [[p.x, p.y, getattr(p, "z", 0.0)] for p in result.pose_landmarks[0]],
            dtype=np.float32,
        )
        vis = np.array([getattr(p, "visibility", 1.0) for p in result.pose_landmarks[0]], dtype=np.float32)
        if self._prev is not None and self._prev.shape == raw.shape:
            raw = 0.40 * raw + 0.60 * self._prev
        self._prev = raw.copy()
        return PoseState(landmarks=raw, visibility=vis)

    def reset(self) -> None:
        self._prev = None

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass
