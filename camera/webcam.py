"""Threaded webcam capture for VisionAI."""

from __future__ import annotations

import sys
import threading
import time
from typing import Optional

import cv2


class WebcamStream:
    """Captures webcam frames continuously in a background thread."""

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height

        self.capture = self._open_camera()

        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(
                f"Unable to open webcam index {index}. "
                "Check camera permissions or try another camera index."
            )

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))

        # Reduce buffering to help keep frames current.
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._frame_lock = threading.Lock()
        self._frame: Optional[cv2.typing.MatLike] = None

        self._running = False
        self._thread = threading.Thread(
            target=self._update_loop,
            name="VisionAI-Webcam",
            daemon=True,
        )

    def _open_camera(self):
        """Open the camera using a suitable OpenCV backend."""

        if sys.platform == "win32":
            capture = cv2.VideoCapture(
                self.index,
                cv2.CAP_DSHOW,
            )

            if capture.isOpened():
                return capture

            capture.release()

        # Default backend on other systems, or Windows fallback.
        return cv2.VideoCapture(self.index)

    def start(self) -> "WebcamStream":
        """Start background webcam capture."""

        if self._running:
            return self

        if not self.capture.isOpened():
            raise RuntimeError("Webcam connection is not available.")

        self._running = True
        self._thread.start()

        return self

    def _update_loop(self) -> None:
        """Continuously read frames from the webcam."""

        while self._running:
            success, frame = self.capture.read()

            if not success or frame is None:
                time.sleep(0.02)
                continue

            with self._frame_lock:
                self._frame = frame

    def read(self) -> Optional[cv2.typing.MatLike]:
        """Return the latest available webcam frame."""

        with self._frame_lock:
            if self._frame is None:
                return None

            return self._frame.copy()

    def stop(self) -> None:
        """Stop capture and release the webcam."""

        self._running = False

        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

        self.capture.release()

        with self._frame_lock:
            self._frame = None

    def __enter__(self) -> "WebcamStream":
        return self.start()

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.stop()