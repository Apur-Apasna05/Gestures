"""
Personalization and User Calibration Data Models for Samvaad (Phase 22).
"""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional
import uuid


@dataclass
class HandSizeCalibration:
    """User-specific hand geometric scaling baselines."""

    palm_length: float = 0.18
    hand_span: float = 0.22
    scale_calibration_factor: float = 1.0


@dataclass
class FacialBaselineCalibration:
    """User-specific neutral resting facial landmarks baseline."""

    resting_eyebrow_elevation: float = 0.20
    resting_eyebrow_furrow: float = 0.18
    resting_mouth_aspect: float = 0.15
    resting_smile_offset: float = 0.0


@dataclass
class UserCalibrationProfile:
    """Complete personalized profile for an individual sign language user."""

    user_id: str = field(default_factory=lambda: f"user_{str(uuid.uuid4())[:6]}")
    user_name: str = "Default User"
    hand_calibration: HandSizeCalibration = field(default_factory=HandSizeCalibration)
    facial_calibration: FacialBaselineCalibration = field(default_factory=FacialBaselineCalibration)
    custom_confidence_threshold: float = 0.70
    custom_signing_speed_factor: float = 1.0
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "user_name": self.user_name,
            "hand_calibration": {
                "palm_length": round(self.hand_calibration.palm_length, 4),
                "hand_span": round(self.hand_calibration.hand_span, 4),
                "scale_calibration_factor": round(self.hand_calibration.scale_calibration_factor, 4),
            },
            "facial_calibration": {
                "resting_eyebrow_elevation": round(self.facial_calibration.resting_eyebrow_elevation, 4),
                "resting_eyebrow_furrow": round(self.facial_calibration.resting_eyebrow_furrow, 4),
                "resting_mouth_aspect": round(self.facial_calibration.resting_mouth_aspect, 4),
                "resting_smile_offset": round(self.facial_calibration.resting_smile_offset, 4),
            },
            "custom_confidence_threshold": round(self.custom_confidence_threshold, 2),
            "custom_signing_speed_factor": round(self.custom_signing_speed_factor, 2),
            "created_at": round(self.created_at, 2),
        }
