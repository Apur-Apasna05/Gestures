"""
MediaPipe Hand Detector Pipeline for Samvaad.

Provides real-time 21 3D hand landmark extraction, multi-hand detection,
and handedness classification using Google MediaPipe Tasks Vision API.
"""

import logging
import os
import time
import urllib.request
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from backend.config.settings import HandDetectionSettings
from backend.hand_detection.models import (
    HandData,
    HandDetectionResult,
    LandmarkPoint,
)

logger = logging.getLogger(__name__)

OFFICIAL_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def ensure_model_file(model_path_str: str) -> str:
    """
    Ensure the MediaPipe hand landmarker model task file is available on disk.
    Downloads the official model asset automatically if absent.

    Args:
        model_path_str: Target file path.

    Returns:
        str: Absolute path to the verified model file.
    """
    model_path = Path(model_path_str)
    if not model_path.is_absolute():
        model_path = Path.cwd() / model_path

    if not model_path.exists() or model_path.stat().st_size == 0:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading official MediaPipe Hand Landmarker model to %s...", model_path)
        try:
            urllib.request.urlretrieve(OFFICIAL_MODEL_URL, str(model_path))
            logger.info("Model download complete (size: %.2f MB).", model_path.stat().st_size / (1024 * 1024))
        except Exception as e:
            logger.error("Failed to download model from %s: %s", OFFICIAL_MODEL_URL, e)
            raise RuntimeError(
                f"Could not download hand landmarker model to {model_path}. "
                f"Please check your internet connection or place 'hand_landmarker.task' manually."
            ) from e

    return str(model_path)


class HandDetector:
    """
    Encapsulates MediaPipe Hand Landmarker detection pipeline.

    Processes video frames to extract 21 3D landmarks per detected hand,
    computes inference latency, and handles handedness classification.
    """

    def __init__(self, config: Optional[HandDetectionSettings] = None) -> None:
        """
        Initialize HandDetector with configuration.

        Args:
            config: HandDetectionSettings instance. If None, default settings are used.
        """
        self.config = config or HandDetectionSettings()
        self._landmarker: Optional[vision.HandLandmarker] = None
        self._is_active = False

        self._init_detector()

    def _init_detector(self) -> None:
        """Initialize MediaPipe HandLandmarker from task asset."""
        model_abs_path = ensure_model_file(self.config.model_path)

        base_options = python.BaseOptions(model_asset_path=model_abs_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=self.config.max_num_hands,
            min_hand_detection_confidence=self.config.min_detection_confidence,
            min_hand_presence_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._is_active = True
        logger.info(
            "HandDetector initialized successfully (max_hands=%d, min_det_conf=%.2f, min_track_conf=%.2f)",
            self.config.max_num_hands,
            self.config.min_detection_confidence,
            self.config.min_tracking_confidence,
        )

    def process(self, frame: np.ndarray) -> HandDetectionResult:
        """
        Process a single BGR video frame and extract hand landmarks.

        Args:
            frame: BGR image frame from camera as numpy array.

        Returns:
            HandDetectionResult containing list of HandData, latency, and timestamp.
        """
        t_start = time.perf_counter()
        timestamp = time.time()

        if frame is None or frame.size == 0 or not self._is_active or self._landmarker is None:
            return HandDetectionResult(hands=[], inference_time_ms=0.0, timestamp=timestamp)

        # Convert BGR to RGB (required by MediaPipe Image) with contiguous C-memory alignment
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        try:
            mp_results = self._landmarker.detect(mp_image)
        except Exception as e:
            logger.error("Error during MediaPipe hand detection: %s", e)
            return HandDetectionResult(hands=[], inference_time_ms=0.0, timestamp=timestamp)

        detected_hands: list[HandData] = []

        if mp_results.hand_landmarks:
            for idx, raw_landmarks in enumerate(mp_results.hand_landmarks):
                # Extract handedness label & confidence score
                handedness_label = "Unknown"
                confidence = 1.0

                if mp_results.handedness and idx < len(mp_results.handedness):
                    categories = mp_results.handedness[idx]
                    if categories:
                        cat = categories[0]
                        # category_name or display_name
                        handedness_label = cat.category_name or cat.display_name or "Unknown"
                        confidence = float(cat.score)

                # Extract 21 landmark points
                landmarks = [
                    LandmarkPoint(
                        x=float(lm.x),
                        y=float(lm.y),
                        z=float(lm.z),
                        visibility=getattr(lm, "visibility", None),
                    )
                    for lm in raw_landmarks
                ]

                detected_hands.append(
                    HandData(
                        handedness=handedness_label,
                        confidence=confidence,
                        landmarks=landmarks,
                    )
                )

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0

        return HandDetectionResult(
            hands=detected_hands,
            inference_time_ms=latency_ms,
            timestamp=timestamp,
        )

    def close(self) -> None:
        """Release MediaPipe native resources."""
        if self._is_active and self._landmarker:
            logger.info("Closing HandDetector resources...")
            try:
                self._landmarker.close()
            except Exception as e:
                logger.error("Error closing MediaPipe HandLandmarker: %s", e)
            finally:
                self._landmarker = None
                self._is_active = False

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
