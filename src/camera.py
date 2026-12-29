"""Thread-safe OpenCV webcam capture wrapper for SignBridge."""

from __future__ import annotations

import base64
import threading
import time
from typing import Optional

import cv2
import numpy as np


def decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    """Decode a base64-encoded image (or data URL) into an OpenCV BGR frame."""
    if not data_url:
        return None

    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw_bytes = base64.b64decode(encoded)
    except Exception:
        return None

    if not raw_bytes:
        return None

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return frame


def encode_frame_jpeg(frame: np.ndarray, quality: int = 80) -> Optional[bytes]:
    """Encode a BGR OpenCV frame to JPEG bytes."""
    if frame is None or frame.size == 0:
        return None
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return encoded.tobytes() if ok else None


class CameraManager:
    """Manages an OpenCV VideoCapture device safely across threads."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._last_frame_time = 0.0
        self._fps = 0.0

    @property
    def is_open(self) -> bool:
        with self._lock:
            return bool(self._cap is not None and self._cap.isOpened())

    @property
    def fps(self) -> float:
        return self._fps

    def start(self) -> bool:
        """Open the webcam if it is not already open."""
        with self._lock:
            if self._cap is not None and self._cap.isOpened():
                return True

            cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                cap.release()
                return False

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap = cap
            self._last_frame_time = time.perf_counter()
            self._fps = 0.0
            return True

    def read(self, flip_horizontal: bool = False) -> Optional[np.ndarray]:
        """Grab one frame from the webcam and update the FPS estimate."""
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                return None

            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None

            now = time.perf_counter()
            elapsed = now - self._last_frame_time
            if elapsed > 0:
                self._fps = 1.0 / elapsed
            self._last_frame_time = now

            if flip_horizontal:
                frame = cv2.flip(frame, 1)
            return frame

    def stop(self) -> None:
        """Release the webcam device."""
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._fps = 0.0
