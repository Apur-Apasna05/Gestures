"""
Two-Handed Sign Language Data Models for Samvaad (Phase 18).
"""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional


@dataclass
class BimanualMetrics:
    """Relative spatial and orientation metrics between Left and Right hands."""

    inter_wrist_distance: float
    inter_index_tip_distance: float
    inter_thumb_tip_distance: float
    palms_parallelism_score: float  # Cosine similarity of palm normal vectors [-1.0, 1.0]
    hands_symmetric: bool = False
    both_hands_present: bool = True

    def to_dict(self) -> dict:
        return {
            "inter_wrist_distance": round(self.inter_wrist_distance, 4),
            "inter_index_tip_distance": round(self.inter_index_tip_distance, 4),
            "inter_thumb_tip_distance": round(self.inter_thumb_tip_distance, 4),
            "palms_parallelism_score": round(self.palms_parallelism_score, 4),
            "hands_symmetric": self.hands_symmetric,
            "both_hands_present": self.both_hands_present,
        }


@dataclass
class TwoHandedPrediction:
    """Classification result for a compound bimanual sign."""

    label: str
    confidence: float
    is_two_handed: bool
    bimanual_metrics: Optional[BimanualMetrics] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "is_two_handed": self.is_two_handed,
            "bimanual_metrics": self.bimanual_metrics.to_dict() if self.bimanual_metrics else None,
            "timestamp": round(self.timestamp, 2),
        }
