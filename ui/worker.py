from __future__ import annotations

import queue
import threading
import time

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from config.settings import Settings
from core.camera import CameraError
from core.processor import FrameProcessor


class CaptureWorker(QThread):
    frame_ready = Signal(QImage, float, bool, int, float, float, bool, float)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    camera_started = Signal()
    camera_stopped = Signal()

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self._settings = settings
        self._lock = threading.Lock()
        self._commands: queue.Queue[tuple[str, object]] = queue.Queue()
        self._stop_flag = threading.Event()
        self._processor: FrameProcessor | None = None

    def set_settings(self, settings: Settings) -> None:
        with self._lock:
            self._settings = settings

    def request_start(self, camera_index: int) -> None:
        self._commands.put(("start", camera_index))

    def request_stop(self) -> None:
        self._commands.put(("stop", None))

    def stop_worker(self) -> None:
        self._stop_flag.set()
        self._commands.put(("stop", None))
        self.wait(3000)

    def run(self) -> None:
        while not self._stop_flag.is_set():
            try:
                cmd, payload = self._commands.get(timeout=0.03)
            except queue.Empty:
                cmd = None

            if cmd == "start":
                self._start_camera(int(payload))
            elif cmd == "stop":
                self._stop_camera()

            if self._processor is None or not self._processor.camera or not self._processor.camera.is_open:
                continue

            t0 = time.perf_counter()
            try:
                with self._lock:
                    s = self._settings
                result = self._processor.process_one()
            except Exception as exc:
                self.error_occurred.emit(f"Processing error: {exc}")
                self._stop_camera()
                continue

            if result is None:
                self.error_occurred.emit("Camera stream interrupted. Check connection or permissions.")
                self._stop_camera()
                continue

            rgb = result.rgb
            h, w, _ = rgb.shape
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
            self.frame_ready.emit(
                qimg, result.fps, result.face_detected, result.hands_detected,
                result.yaw, result.pitch, result.pose_detected, result.jaw_open,
            )
            frame_ms = (time.perf_counter() - t0) * 1000.0
            target_ms = 1000.0 / max(5, min(30, s.target_fps))
            if frame_ms < target_ms:
                self.msleep(int(target_ms - frame_ms))

        self._stop_camera()

    def _start_camera(self, camera_index: int) -> None:
        self._stop_camera()
        try:
            with self._lock:
                s = self._settings
                s.camera_index = camera_index
            proc = FrameProcessor(s)
            proc.start()
            self._processor = proc
            self.status_changed.emit("Camera active — tracking initialized")
            self.camera_started.emit()
        except Exception as exc:
            self._processor = None
            self.error_occurred.emit(str(exc))
            self.status_changed.emit("Camera unavailable")

    def _stop_camera(self) -> None:
        if self._processor is not None:
            self._processor.close()
            self._processor = None
            self.camera_stopped.emit()
