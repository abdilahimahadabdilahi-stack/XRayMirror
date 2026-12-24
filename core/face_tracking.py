from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions, vision

MODEL_DIR = Path(__file__).resolve().parent.parent / "assets" / "models"
FACE_MODEL = MODEL_DIR / "face_landmarker.task"

LANDMARK_IDS = np.array(
    [10, 152, 234, 454, 33, 263, 133, 362, 1, 168, 61, 291], dtype=np.int32
)
CANONICAL_ANCHORS = np.array(
    [
        [0.50, 0.13],
        [0.50, 0.88],
        [0.24, 0.52],
        [0.76, 0.52],
        [0.33, 0.38],
        [0.67, 0.38],
        [0.44, 0.39],
        [0.56, 0.39],
        [0.50, 0.58],
        [0.50, 0.36],
        [0.41, 0.70],
        [0.59, 0.70],
    ],
    dtype=np.float32,
)


@dataclass
class FaceState:
    landmarks: np.ndarray
    center: np.ndarray
    affine: np.ndarray
    yaw: float
    pitch: float
    roll: float
    scale: float
    jaw_open: float = 0.0
    pose_matrix: np.ndarray | None = None


def _to_mp_image(rgb: np.ndarray) -> Image:
    data = np.ascontiguousarray(rgb, dtype=np.uint8)
    try:
        return Image(image_format=ImageFormat.SRGB, data=data)
    except TypeError:
        return Image(ImageFormat.SRGB, data)


def _pose_from_matrix(matrix: np.ndarray) -> tuple[float, float, float]:
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    sy = np.sqrt(max(0.0, r[0, 0] ** 2 + r[1, 0] ** 2))
    if sy > 1e-6:
        x = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
        y = np.degrees(np.arctan2(-r[2, 0], sy))
        z = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    else:
        x = np.degrees(np.arctan2(-r[1, 2], r[1, 1]))
        y = np.degrees(np.arctan2(-r[2, 0], sy))
        z = 0.0
    return float(x), float(y), float(z)


class FaceTracker:
    def __init__(self, model_path: Path | str | None = None):
        path = Path(model_path) if model_path else FACE_MODEL
        if not path.exists():
            raise FileNotFoundError(f"Face landmarker model not found: {path}")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._prev_landmarks: np.ndarray | None = None
        self._prev_jaw: float = 0.0

    def detect(self, rgb: np.ndarray) -> FaceState | None:
        h, w = rgb.shape[:2]
        result = self._landmarker.detect(_to_mp_image(rgb))
        if not result.face_landmarks:
            self._prev_landmarks = None
            self._prev_jaw = 0.0
            return None

        raw = np.array(
            [[p.x, p.y, getattr(p, "z", 0.0)] for p in result.face_landmarks[0]],
            dtype=np.float32,
        )
        if self._prev_landmarks is not None and self._prev_landmarks.shape == raw.shape:
            raw = 0.45 * raw + 0.55 * self._prev_landmarks
        self._prev_landmarks = raw.copy()

        pts = raw[LANDMARK_IDS, :2].copy()
        pts[:, 0] *= w
        pts[:, 1] *= h

        affine, inliers = cv2.estimateAffine2D(
            CANONICAL_ANCHORS * np.array([w, h], dtype=np.float32),
            pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=0.08 * min(w, h),
        )
        if affine is None or (inliers is not None and int(inliers.sum()) < 6):
            affine, _ = cv2.estimateAffine2D(
                CANONICAL_ANCHORS * np.array([w, h], dtype=np.float32), pts
            )
        if affine is None:
            affine = np.array([[w, 0, 0], [0, h, 0]], dtype=np.float32)

        pose_mat = None
        if result.facial_transformation_matrixes:
            pose_mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float32)
            pitch, yaw, roll = _pose_from_matrix(pose_mat)
        else:
            eye_l, eye_r = raw[33], raw[263]
            nose = raw[1]
            yaw = float(np.clip((nose[0] - (eye_l[0] + eye_r[0]) / 2) * 180, -45, 45))
            pitch = 0.0
            roll = float(np.degrees(np.arctan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0])))
        yaw = float(np.clip(yaw, -50, 50))
        pitch = float(np.clip(pitch, -40, 40))
        roll = float(np.clip(roll, -35, 35))

        face_h = max(0.05, float(raw[152, 1] - raw[10, 1]))
        lip_gap = max(0.0, float(raw[14, 1] - raw[13, 1])) / face_h
        chin_drop = float(raw[152, 1] - raw[1, 1]) / face_h
        jaw_metric = max(
            (lip_gap - 0.025) / 0.13,
            (chin_drop - 0.50) / 0.18,
        )
        jaw_target = float(np.clip(jaw_metric, 0.0, 1.0))
        self._prev_jaw = 0.35 * jaw_target + 0.65 * self._prev_jaw

        center = np.array([raw[1, 0] * w, raw[1, 1] * h], dtype=np.float32)
        eye_dist = float(np.linalg.norm(pts[4] - pts[5]))
        scale = max(eye_dist / (0.34 * w), 0.2)

        return FaceState(
            landmarks=raw,
            center=center,
            affine=affine.astype(np.float32),
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            scale=scale,
            jaw_open=self._prev_jaw,
            pose_matrix=pose_mat,
        )

    def reset(self) -> None:
        self._prev_landmarks = None
        self._prev_jaw = 0.0

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass
