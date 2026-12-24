from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from config.settings import Settings
from core.camera import Camera
from core.face_tracking import FaceTracker
from core.hand_tracking import HandTracker
from core.pose_tracking import PoseTracker
from core.xray_renderer import XRayRenderer


@dataclass
class ProcessedFrame:
    rgb: np.ndarray
    fps: float
    face_detected: bool
    hands_detected: int
    yaw: float
    pitch: float
    pose_detected: bool = False
    jaw_open: float = 0.0


class FrameProcessor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.camera: Camera | None = None
        self.face_tracker: FaceTracker | None = None
        self.hand_tracker: HandTracker | None = None
        self.pose_tracker: PoseTracker | None = None
        self.renderer = XRayRenderer()
        self._frame_times: list[float] = []
        self._last_error: str | None = None
        self._hand_idle = 0
        self._last_hands: list = []

    def start(self) -> None:
        if self.camera is not None and self.camera.is_open:
            return
        cam = Camera(index=self.settings.camera_index, width=640, height=480, fps=30)
        cam.start()
        self.camera = cam
        if self.face_tracker is None:
            self.face_tracker = FaceTracker()
        if self.hand_tracker is None:
            self.hand_tracker = HandTracker()
        if self.pose_tracker is None:
            self.pose_tracker = PoseTracker()
        self._frame_times.clear()
        self._last_error = None

    def stop(self) -> None:
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        if self.face_tracker is not None:
            self.face_tracker.reset()
        if self.hand_tracker is not None:
            self.hand_tracker.reset()
        if self.pose_tracker is not None:
            self.pose_tracker.reset()
        self._frame_times.clear()
        self._hand_idle = 0
        self._last_hands = []

    def process_one(self) -> ProcessedFrame | None:
        if self.camera is None or not self.camera.is_open:
            return None
        bgr = self.camera.read()
        if bgr is None:
            return None
        now = time.monotonic()
        self._frame_times.append(now)
        self._frame_times = [t for t in self._frame_times if now - t < 1.5]
        fps = len(self._frame_times) / max(0.1, min(1.5, now - self._frame_times[0])) if len(self._frame_times) > 1 else 0.0

        if self.settings.mirror:
            bgr = bgr[:, ::-1].copy()

        s = self.settings
        need_face = any(s.layers.get(k, False) for k in ("skull", "brain", "muscles", "eyes", "jaw", "teeth"))
        need_hand = s.layers.get("hand_bones", False)
        need_pose = s.layers.get("full_body", False)

        face = self.face_tracker.detect(bgr) if (need_face and self.face_tracker) else None
        pose = self.pose_tracker.detect(bgr) if (need_pose and self.pose_tracker) else None
        if need_hand and self.hand_tracker:
            if self._hand_idle == 0 or (self._hand_idle % 2 == 0):
                hands = self.hand_tracker.detect(bgr)
                self._hand_idle = 0 if hands else 1
                self._last_hands = hands
            else:
                hands = self._last_hands
                self._hand_idle += 1
        else:
            hands = []
            self._last_hands = []
            self._hand_idle = 0

        out_bgr = self.renderer.render(bgr, s, face, hands, pose)
        rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        return ProcessedFrame(
            rgb=rgb,
            fps=fps,
            face_detected=face is not None,
            hands_detected=len(hands),
            yaw=face.yaw if face else 0.0,
            pitch=face.pitch if face else 0.0,
            pose_detected=pose is not None,
            jaw_open=face.jaw_open if face else 0.0,
        )

    def close(self) -> None:
        self.stop()
        if self.face_tracker is not None:
            self.face_tracker.close()
            self.face_tracker = None
        if self.hand_tracker is not None:
            self.hand_tracker.close()
            self.hand_tracker = None
        if self.pose_tracker is not None:
            self.pose_tracker.close()
            self.pose_tracker = None
