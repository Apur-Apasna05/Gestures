"""
Facial Expression and Non-Manual Marker Data Models for Samvaad.

Defines sign language facial expression taxonomy, cautious phrasing containers,
and temporal smoothing representations.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Dict, Optional


class FacialExpression(str, Enum):
    """Linguistic and affective facial expression categories in sign language."""

    NEUTRAL = "NEUTRAL"
    QUESTIONING = "QUESTIONING"  # Eyebrows raised, head tilted
    INTENSE_CONFUSED = "INTENSE_CONFUSED"  # Eyebrows furrowed, focused
    POLITE_SMILING = "POLITE_SMILING"  # Friendly mouth smile
    SURPRISED_MOUTHING = "SURPRISED_MOUTHING"  # Raised brows + mouth opened
    AFFIRMATIVE_NOD = "AFFIRMATIVE_NOD"  # Head pitch downward nod
    NEGATION_SHAKE = "NEGATION_SHAKE"  # Head yaw left/right shake
    UNCERTAIN = "UNCERTAIN"  # Ambiguous / low confidence


@dataclass
class ExpressionResult:
    """Instantaneous frame expression classification result."""

    expression: FacialExpression = FacialExpression.NEUTRAL
    confidence: float = 1.0
    cautious_description: str = "Neutral"
    raw_scores: Dict[str, float] = field(default_factory=dict)
    is_neutral: bool = True
    latency_ms: float = 0.0

    @property
    def is_questioning(self) -> bool:
        return self.expression == FacialExpression.QUESTIONING

    @property
    def is_negation(self) -> bool:
        return self.expression == FacialExpression.NEGATION_SHAKE

    @property
    def is_affirmation(self) -> bool:
        return self.expression == FacialExpression.AFFIRMATIVE_NOD

    def to_dict(self) -> dict:
        return {
            "expression": self.expression.value,
            "confidence": round(self.confidence, 4),
            "cautious_description": self.cautious_description,
            "raw_scores": {k: round(v, 4) for k, v in self.raw_scores.items()},
            "latency_ms": round(self.latency_ms, 2),
        }


@dataclass
class SmoothedExpression:
    """Temporally filtered expression prediction across a rolling frame window."""

    stable_expression: FacialExpression = FacialExpression.NEUTRAL
    stable_confidence: float = 1.0
    cautious_description: str = "Neutral"
    stability_ratio: float = 1.0
    is_stable: bool = True
    instant_expression: FacialExpression = FacialExpression.NEUTRAL
    instant_confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "stable_expression": self.stable_expression.value,
            "stable_confidence": round(self.stable_confidence, 4),
            "cautious_description": self.cautious_description,
            "stability_ratio": round(self.stability_ratio, 2),
            "is_stable": self.is_stable,
            "instant_expression": self.instant_expression.value,
        }
