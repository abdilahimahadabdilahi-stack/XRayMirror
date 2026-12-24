from __future__ import annotations

import threading
import time

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: np.ndarray | None = None
        self._seq = 0

    @staticmethod
    def list_cameras(max_index: int = 6) -> list[dict]:
        found: list[dict] = []
        misses = 0
        backend = getattr(cv2, "CAP_DSHOW", None)
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
            if cap.isOpened():
                misses = 0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                found.append(
                    {
                        "index": idx,
                        "label": f"Camera {idx} ({width}x{height})" if width and height else f"Camera {idx}",
                    }
                )
                cap.release()
            else:
                misses += 1
                if misses >= 3:
                    break
        return found

    def start(self) -> None:
        with self._lock:
            if self._cap is not None and self._cap.isOpened():
                return
            backend = getattr(cv2, "CAP_DSHOW", None)
            cap = cv2.VideoCapture(self.index, backend) if backend is not None else cv2.VideoCapture(self.index)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.index)
            if not cap.isOpened():
                raise CameraError(
                    f"Cannot open camera {self.index}. It may be in use by another app "
                    "or camera permission has been denied."
                )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                cap.release()
                raise CameraError(
                    f"Camera {self.index} opened but did not return a frame. "
                    "Check camera permissions and connections."
                )
            self._cap = cap
            self._latest = frame
            self._seq = 1
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._grab_loop, args=(cap,), daemon=True)
            self._thread.start()

    def _grab_loop(self, cap: cv2.VideoCapture) -> None:
        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            with self._lock:
                self._latest = frame
                self._seq += 1

    def read(self, timeout: float = 0.18) -> np.ndarray | None:
        with self._lock:
            seq = self._seq
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._stop_event.is_set():
            with self._lock:
                if self._seq > seq and self._latest is not None:
                    return self._latest
            time.sleep(0.004)
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                return None
            return self._latest

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._latest = None

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass
