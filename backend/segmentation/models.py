"""
Continuous Sign Segmentation and Kinematic Phase Data Models for Samvaad (Phase 21).
"""

from dataclasses import dataclass, field
from enum import Enum
import time


class KinematicPhase(str, Enum):
    """Linguistic and physical phases of continuous signing movements."""

    PREPARATION = "PREPARATION"  # Movement moving from rest to signing space
    STROKE = "STROKE"  # Peak lexical information phase of the sign
    HOLD = "HOLD"  # Stationary hold at sign target
    RETRACTION = "RETRACTION"  # Movement returning toward rest or next sign
    COARTICULATION = "COARTICULATION"  # Transitional movement between signs


@dataclass
class SignBoundaryEvent:
    """Detection of a boundary between two continuous signs."""

    is_boundary: bool
    phase: KinematicPhase
    velocity: float
    acceleration: float
    confidence: float = 0.85
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "is_boundary": self.is_boundary,
            "phase": self.phase.value,
            "velocity": round(self.velocity, 4),
            "acceleration": round(self.acceleration, 4),
            "confidence": round(self.confidence, 3),
            "timestamp": round(self.timestamp, 2),
        }
