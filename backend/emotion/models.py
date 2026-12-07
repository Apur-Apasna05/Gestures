"""
Affective State and Emotion Data Models for Samvaad (Phase 19).
"""

from dataclasses import dataclass, field
from enum import Enum
import time


class EmotionCategory(str, Enum):
    """Categorical affective states derived from multimodal cues."""

    CALM_NEUTRAL = "CALM_NEUTRAL"
    JOYFUL = "JOYFUL"
    URGENT_DISTRESS = "URGENT_DISTRESS"
    SERIOUS_FOCUSED = "SERIOUS_FOCUSED"
    CONFUSED_CURIOUS = "CONFUSED_CURIOUS"


@dataclass
class AffectiveState:
    """Continuous valence-arousal representation and categorical emotion."""

    primary_emotion: EmotionCategory
    valence: float  # [-1.0 (negative/distressed) to +1.0 (positive/joyful)]
    arousal: float  # [0.0 (calm/still) to 1.0 (intense/animated)]
    confidence: float = 0.85
    tts_rate_modifier: float = 1.0
    tts_pitch_modifier: float = 1.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "primary_emotion": self.primary_emotion.value,
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "confidence": round(self.confidence, 3),
            "tts_rate_modifier": round(self.tts_rate_modifier, 2),
            "tts_pitch_modifier": round(self.tts_pitch_modifier, 2),
            "timestamp": round(self.timestamp, 2),
        }
