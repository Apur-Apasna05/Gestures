"""
User Personalization and Calibration Manager for Samvaad (Phase 22).
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

from backend.hand_detection.models import HandData
from backend.face_detection.models import FaceData
from backend.personalization.models import (
    UserCalibrationProfile,
    HandSizeCalibration,
    FacialBaselineCalibration,
)

logger = logging.getLogger(__name__)

DEFAULT_PROFILES_DIR = Path("config/profiles")


class UserPersonalizationManager:
    """
    Calibrates, saves, loads, and applies user-specific physical and facial baselines.
    """

    def __init__(self, profiles_dir: Optional[Path] = None) -> None:
        self.profiles_dir = profiles_dir or DEFAULT_PROFILES_DIR
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self.active_profile = UserCalibrationProfile()

    def calibrate_hand_size(self, hand_samples: List[HandData]) -> HandSizeCalibration:
        """
        Calibrate user-specific hand dimensions from calibration frames.
        """
        if not hand_samples:
            return HandSizeCalibration()

        palm_lengths = []
        hand_spans = []

        for hand in hand_samples:
            wrist = np.array([hand.wrist.x, hand.wrist.y, hand.wrist.z])
            middle_mcp = np.array([hand.landmarks[9].x, hand.landmarks[9].y, hand.landmarks[9].z])
            thumb_tip = np.array([hand.thumb_tip.x, hand.thumb_tip.y, hand.thumb_tip.z])
            pinky_tip = np.array([hand.pinky_tip.x, hand.pinky_tip.y, hand.pinky_tip.z])

            palm_lengths.append(float(np.linalg.norm(middle_mcp - wrist)))
            hand_spans.append(float(np.linalg.norm(pinky_tip - thumb_tip)))

        avg_palm = float(np.mean(palm_lengths))
        avg_span = float(np.mean(hand_spans))
        scale_factor = float(0.20 / max(1e-4, avg_palm))

        calibration = HandSizeCalibration(
            palm_length=avg_palm,
            hand_span=avg_span,
            scale_calibration_factor=scale_factor,
        )
        self.active_profile.hand_calibration = calibration
        logger.info("Hand size calibrated: Palm=%.3f, Span=%.3f, ScaleFactor=%.3f",
                    avg_palm, avg_span, scale_factor)
        return calibration

    def calibrate_facial_baseline(self, face_samples: List[FaceData]) -> FacialBaselineCalibration:
        """
        Calibrate neutral resting facial expression metrics from calibration frames.
        """
        if not face_samples:
            return FacialBaselineCalibration()

        elevations = []
        mouth_aspects = []
        smiles = []

        for face in face_samples:
            feat = face.features
            elevations.append((feat.left_eyebrow_elevation + feat.right_eyebrow_elevation) / 2.0)
            mouth_aspects.append(feat.mouth_open_ratio)
            smiles.append(feat.mouth_smile_ratio)

        calibration = FacialBaselineCalibration(
            resting_eyebrow_elevation=float(np.mean(elevations)),
            resting_mouth_aspect=float(np.mean(mouth_aspects)),
            resting_smile_offset=float(np.mean(smiles)),
        )
        self.active_profile.facial_calibration = calibration
        logger.info("Facial baseline calibrated: Eyebrow=%.3f, Mouth=%.3f, Smile=%.3f",
                    calibration.resting_eyebrow_elevation, calibration.resting_mouth_aspect, calibration.resting_smile_offset)
        return calibration

    def save_profile(self, profile_name: Optional[str] = None) -> str:
        """Persist active profile to JSON."""
        name = profile_name or self.active_profile.user_id
        path = self.profiles_dir / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.active_profile.to_dict(), f, indent=2)
        logger.info("Saved user calibration profile to %s", path)
        return str(path)

    def load_profile(self, filepath: Path) -> UserCalibrationProfile:
        """Load user profile from JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        hand_data = data.get("hand_calibration", {})
        face_data = data.get("facial_calibration", {})

        profile = UserCalibrationProfile(
            user_id=data.get("user_id", "user_default"),
            user_name=data.get("user_name", "Default User"),
            hand_calibration=HandSizeCalibration(**hand_data),
            facial_calibration=FacialBaselineCalibration(**face_data),
            custom_confidence_threshold=data.get("custom_confidence_threshold", 0.70),
            custom_signing_speed_factor=data.get("custom_signing_speed_factor", 1.0),
        )
        self.active_profile = profile
        logger.info("Loaded user calibration profile: %s (%s)", profile.user_name, profile.user_id)
        return profile
