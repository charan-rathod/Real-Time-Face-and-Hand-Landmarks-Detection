"""Webcam initialization, frame reading, and safe resource cleanup."""

from __future__ import annotations

import sys
import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or returns invalid frames."""


class WebcamStream:
    """Manages an OpenCV VideoCapture stream with graceful Windows error handling."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 800,
        height: int = 600,
        flip_horizontal: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.flip_horizontal = flip_horizontal
        self._capture: cv2.VideoCapture | None = None

    @property
    def is_opened(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> "WebcamStream":
        """Open the webcam and configure target resolution."""
        if self.camera_index < 0:
            raise CameraError(f"Invalid camera index: {self.camera_index}. Must be >= 0.")

        capture = self._create_capture(self.camera_index)
        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Unable to open webcam at index {self.camera_index}. "
                "Verify that a camera is connected, enabled in Windows Privacy settings, "
                "and not currently in use by another application."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._capture = capture
        return self

    @staticmethod
    def _create_capture(camera_index: int) -> cv2.VideoCapture:
        if sys.platform.startswith("win"):
            # DirectShow avoids common MSMF initialization hangs/errors on Windows webcams.
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(camera_index)

    def read(self) -> np.ndarray:
        """Read and validate one BGR frame from the webcam."""
        if not self.is_opened or self._capture is None:
            raise CameraError("Webcam is not opened. Call open() before read().")

        success, frame = self._capture.read()
        if not success or frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise CameraError(
                f"Failed to read a valid frame from camera index {self.camera_index}."
            )

        if self.flip_horizontal:
            frame = cv2.flip(frame, 1)
        return frame

    def release(self) -> None:
        """Release the underlying VideoCapture handle safely."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "WebcamStream":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
