"""
Camera Manager Module for Samvaad.

Encapsulates all camera hardware initialization, frame capture, performance
metrics, error handling, and safe resource release.
"""

import logging
import platform
import sys
import time
from typing import Optional, Tuple
import cv2
import numpy as np

from backend.config.settings import CameraSettings
from backend.camera.exceptions import (
    CameraUnavailableError,
    CameraReadError,
    CameraDisconnectedError,
    CameraConfigurationError,
)

logger = logging.getLogger(__name__)


class CameraManager:
    """
    Manages camera lifecycle, video capture, telemetry, and error recovery.

    Supports both manual start/stop lifecycle and Python context manager protocol.
    """

    def __init__(self, config: Optional[CameraSettings] = None) -> None:
        """
        Initialize CameraManager with configuration.

        Args:
            config: CameraSettings instance. If None, default settings are used.
        """
        self.config = config or CameraSettings()
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_running = False

        # Telemetry & Performance metrics
        self._frame_count: int = 0
        self._dropped_frames: int = 0
        self._fps_history: list[float] = []
        self._max_history: int = 30
        self._last_frame_time: float = 0.0
        self._current_fps: float = 0.0
        self._start_time: float = 0.0

        # Hardware reported properties
        self._actual_width: int = 0
        self._actual_height: int = 0
        self._actual_fps: float = 0.0

    @property
    def is_running(self) -> bool:
        """Return True if camera stream is active and open."""
        return self._is_running and self._cap is not None and self._cap.isOpened()

    @property
    def frame_count(self) -> int:
        """Total number of successfully read frames."""
        return self._frame_count

    @property
    def dropped_frames(self) -> int:
        """Total number of dropped or failed frame reads."""
        return self._dropped_frames

    @property
    def current_fps(self) -> float:
        """Real-time calculated FPS based on rolling window."""
        return self._current_fps

    @property
    def resolution(self) -> Tuple[int, int]:
        """Return current hardware resolution as (width, height)."""
        return self._actual_width, self._actual_height

    def start(self) -> None:
        """
        Open the camera device, configure resolution/FPS, and verify stream.

        Raises:
            CameraUnavailableError: If the device cannot be opened.
            CameraConfigurationError: If invalid parameters were supplied.
        """
        if self.is_running:
            logger.warning("Camera is already running.")
            return

        if self.config.camera_index < 0:
            raise CameraConfigurationError(
                f"Invalid camera index {self.config.camera_index}. Must be >= 0.",
                camera_index=self.config.camera_index,
            )

        logger.info(
            "Attempting to open camera device index: %d (requested: %dx%d @ %d FPS)...",
            self.config.camera_index,
            self.config.width,
            self.config.height,
            self.config.fps,
        )

        # On Windows, try DirectShow (CAP_DSHOW) first for fast start, then CAP_ANY
        cap = None
        if platform.system() == "Windows":
            try:
                cap = cv2.VideoCapture(self.config.camera_index, cv2.CAP_DSHOW)
                if not cap or not cap.isOpened():
                    logger.debug("DSHOW backend failed, trying standard backend...")
                    if cap:
                        cap.release()
                    cap = cv2.VideoCapture(self.config.camera_index)
            except Exception as e:
                logger.debug("Failed opening with CAP_DSHOW: %s", e)
                cap = cv2.VideoCapture(self.config.camera_index)
        else:
            cap = cv2.VideoCapture(self.config.camera_index)

        if not cap or not cap.isOpened():
            if cap:
                cap.release()
            raise CameraUnavailableError(
                f"Unable to open camera at index {self.config.camera_index}. "
                f"Please verify that the camera is securely connected, not in use by another application, "
                f"and that camera permissions are granted.",
                camera_index=self.config.camera_index,
            )

        # Set requested properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        # Query actual hardware properties
        self._actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._actual_fps = cap.get(cv2.CAP_PROP_FPS)

        # Verify a test frame can be captured
        ret, test_frame = cap.read()
        if not ret or test_frame is None:
            cap.release()
            raise CameraUnavailableError(
                f"Camera device {self.config.camera_index} opened but failed to capture initial frame. "
                f"The camera may be busy, permission restricted, or disconnected.",
                camera_index=self.config.camera_index,
            )

        self._cap = cap
        self._is_running = True
        self._start_time = time.time()
        self._last_frame_time = self._start_time
        self._frame_count = 1
        self._dropped_frames = 0
        self._fps_history.clear()

        logger.info(
            "Camera started successfully! Active resolution: %dx%d, Backend reported FPS: %.1f",
            self._actual_width,
            self._actual_height,
            self._actual_fps,
        )

    def read_frame(self) -> np.ndarray:
        """
        Capture and return a single frame from the camera stream.

        Returns:
            np.ndarray: The captured BGR frame as a numpy array.

        Raises:
            CameraReadError: If the frame cannot be captured.
            CameraDisconnectedError: If the device has disconnected.
        """
        if not self.is_running or self._cap is None:
            raise CameraReadError("Camera is not active. Call start() before read_frame().")

        t_start = time.time()
        ret, frame = self._cap.read()
        t_now = time.time()

        if not ret or frame is None:
            self._dropped_frames += 1
            logger.warning(
                "Failed to read frame from camera (total dropped: %d)", self._dropped_frames
            )

            # Check if camera is still physically connected
            if not self._cap.isOpened():
                self._is_running = False
                raise CameraDisconnectedError(
                    f"Camera device {self.config.camera_index} was disconnected.",
                    camera_index=self.config.camera_index,
                )

            raise CameraReadError(
                f"Failed to read frame from camera device {self.config.camera_index}.",
                camera_index=self.config.camera_index,
            )

        # Update metrics
        self._frame_count += 1
        delta = t_now - self._last_frame_time
        self._last_frame_time = t_now

        if delta > 0:
            instant_fps = 1.0 / delta
            self._fps_history.append(instant_fps)
            if len(self._fps_history) > self._max_history:
                self._fps_history.pop(0)
            self._current_fps = sum(self._fps_history) / len(self._fps_history)

        # Apply selfie mirror flip if configured
        if self.config.mirror:
            frame = cv2.flip(frame, 1)

        return frame

    def release(self) -> None:
        """Safely release the camera hardware handle and clean up buffers."""
        if self._cap is not None:
            logger.info("Releasing camera device index %d...", self.config.camera_index)
            try:
                self._cap.release()
            except Exception as e:
                logger.error("Error releasing camera: %s", e)
            finally:
                self._cap = None

        self._is_running = False
        uptime = time.time() - self._start_time if self._start_time > 0 else 0
        logger.info(
            "Camera released cleanly. (Uptime: %.1fs, Frames captured: %d, Dropped: %d)",
            uptime,
            self._frame_count,
            self._dropped_frames,
        )

    def get_stats(self) -> dict:
        """Return a snapshot dictionary of camera telemetry and performance metrics."""
        uptime = time.time() - self._start_time if self._start_time > 0 and self._is_running else 0
        return {
            "camera_index": self.config.camera_index,
            "is_running": self.is_running,
            "width": self._actual_width,
            "height": self._actual_height,
            "target_fps": self.config.fps,
            "current_fps": round(self._current_fps, 1),
            "frame_count": self._frame_count,
            "dropped_frames": self._dropped_frames,
            "uptime_seconds": round(uptime, 1),
            "mirror_mode": self.config.mirror,
        }

    def __enter__(self) -> "CameraManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
