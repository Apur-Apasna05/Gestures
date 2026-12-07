"""
MediaPipe Face Landmarker and Non-Manual Cue Detector for Samvaad.

Extracts 478 3D facial landmarks and computes real-time linguistic non-manual markers
(eyebrow raises, mouth opening, head pose) using Google MediaPipe Tasks Vision API.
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

from backend.config.settings import FaceDetectionSettings
from backend.face_detection.models import (
    FaceLandmarkPoint,
    FaceData,
    FaceDetectionResult,
)
from backend.face_detection.non_manual_markers import extract_non_manual_features

logger = logging.getLogger(__name__)

OFFICIAL_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def ensure_face_model_file(model_path_str: str) -> str:
    """
    Ensure the MediaPipe face landmarker model task file is available on disk.
    Downloads automatically from Google's official repository if missing.
    """
    model_path = Path(model_path_str)
    if not model_path.is_absolute():
        project_root = Path(__file__).resolve().parent.parent.parent
        model_path = project_root / model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.exists() or model_path.stat().st_size == 0:
        logger.info("Face Landmarker model missing at %s. Downloading from Google...", model_path)
        try:
            urllib.request.urlretrieve(OFFICIAL_FACE_MODEL_URL, str(model_path))
            logger.info(
                "Face Landmarker model downloaded successfully (%d bytes).",
                model_path.stat().st_size,
            )
        except Exception as e:
            logger.error("Failed downloading Face Landmarker model: %s", e)
            raise RuntimeError(
                f"Cannot initialize FaceDetector without model file at {model_path}. "
                f"Please verify internet connection or download manually from {OFFICIAL_FACE_MODEL_URL}"
            ) from e

    return str(model_path.resolve())


class FaceDetector:
    """
    Processes video frames to extract 478 3D facial landmarks and compute non-manual markers.
    """

    def __init__(self, config: Optional[FaceDetectionSettings] = None) -> None:
        self.config = config or FaceDetectionSettings()
        self._landmarker: Optional[vision.FaceLandmarker] = None
        self._is_active = False

        if self.config.enabled:
            self._init_detector()

    def _init_detector(self) -> None:
        """Initialize MediaPipe FaceLandmarker from task asset."""
        model_abs_path = ensure_face_model_file(self.config.model_path)

        base_options = python.BaseOptions(model_asset_path=model_abs_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=self.config.max_num_faces,
            min_face_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._is_active = True
        logger.info(
            "FaceDetector initialized successfully (max_faces=%d, min_det_conf=%.2f)",
            self.config.max_num_faces,
            self.config.min_detection_confidence,
        )

    def process(self, frame: Optional[np.ndarray]) -> FaceDetectionResult:
        """
        Detect faces and extract 478 landmarks from an image frame.

        Args:
            frame: OpenCV BGR image frame (H, W, 3).

        Returns:
            FaceDetectionResult containing detected faces and non-manual markers.
        """
        if frame is None or frame.size == 0 or not self._is_active or self._landmarker is None:
            return FaceDetectionResult(faces=[], inference_time_ms=0.0)

        t_start = time.perf_counter()

        # Convert OpenCV BGR to RGB with contiguous memory alignment
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Run MediaPipe Face Landmarker inference
        detection_result = self._landmarker.detect(mp_image)

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0

        if not detection_result.face_landmarks:
            return FaceDetectionResult(faces=[], inference_time_ms=latency_ms)

        faces: list[FaceData] = []
        for face_idx, raw_landmarks in enumerate(detection_result.face_landmarks):
            landmark_points = [
                FaceLandmarkPoint(
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    visibility=float(lm.visibility) if getattr(lm, "visibility", None) is not None else 1.0,
                )
                for lm in raw_landmarks
            ]

            # Convert to numpy array for non-manual marker calculations
            lm_np = np.array([[lm.x, lm.y, lm.z] for lm in landmark_points], dtype=np.float32)
            features = extract_non_manual_features(
                lm_np,
                eyebrow_raise_threshold=self.config.eyebrow_raise_threshold,
                mouth_open_threshold=self.config.mouth_open_threshold,
            )

            face_data = FaceData(
                landmarks=landmark_points,
                confidence=1.0,
                features=features,
            )
            faces.append(face_data)

        return FaceDetectionResult(faces=faces, inference_time_ms=latency_ms)

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception as e:
                logger.warning("Error closing FaceLandmarker: %s", e)
            self._landmarker = None
        self._is_active = False

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
