"""
Unit and Integration Tests for User Personalization and Calibration (Phase 22).
"""

import os
from pathlib import Path
import pytest

from backend.hand_detection.models import LandmarkPoint, HandData
from backend.face_detection.models import FaceData, NonManualFeatures, FaceLandmarkPoint
from backend.personalization.models import UserCalibrationProfile, HandSizeCalibration, FacialBaselineCalibration
from backend.personalization.calibrator import UserPersonalizationManager


def create_test_hand_sample() -> HandData:
    landmarks = [LandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    landmarks[0] = LandmarkPoint(x=0.5, y=0.8, z=0.0)  # Wrist
    landmarks[4] = LandmarkPoint(x=0.3, y=0.4, z=0.0)  # Thumb Tip
    landmarks[9] = LandmarkPoint(x=0.5, y=0.5, z=0.0)  # Middle MCP
    landmarks[20] = LandmarkPoint(x=0.7, y=0.4, z=0.0) # Pinky Tip
    return HandData(handedness="Right", confidence=0.98, landmarks=landmarks)


def create_test_face_sample() -> FaceData:
    features = NonManualFeatures(
        left_eyebrow_elevation=0.22,
        right_eyebrow_elevation=0.22,
        mouth_open_ratio=0.14,
        mouth_smile_ratio=0.02,
    )
    landmarks = [FaceLandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    return FaceData(landmarks=landmarks, features=features)


class TestUserPersonalizationManager:
    """Test hand and facial calibration routines and persistence."""

    def test_hand_size_calibration(self, tmp_path):
        manager = UserPersonalizationManager(profiles_dir=tmp_path)
        samples = [create_test_hand_sample() for _ in range(5)]
        calib = manager.calibrate_hand_size(samples)

        assert calib.palm_length > 0.0
        assert calib.hand_span > 0.0
        assert calib.scale_calibration_factor > 0.0

    def test_facial_baseline_calibration(self, tmp_path):
        manager = UserPersonalizationManager(profiles_dir=tmp_path)
        samples = [create_test_face_sample() for _ in range(5)]
        calib = manager.calibrate_facial_baseline(samples)

        assert round(calib.resting_eyebrow_elevation, 2) == 0.22
        assert round(calib.resting_mouth_aspect, 2) == 0.14

    def test_profile_save_and_load(self, tmp_path):
        manager = UserPersonalizationManager(profiles_dir=tmp_path)
        manager.active_profile.user_name = "Alex"
        manager.active_profile.custom_confidence_threshold = 0.75

        saved_path = manager.save_profile("alex_profile")
        assert os.path.exists(saved_path)

        loaded = manager.load_profile(Path(saved_path))
        assert loaded.user_name == "Alex"
        assert loaded.custom_confidence_threshold == 0.75
