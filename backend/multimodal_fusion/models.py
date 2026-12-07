"""
Multimodal Fusion Data Models and Intent Structures for Samvaad.

Represents fused semantic tokens combining co-occurring manual gestures and non-manual
facial expressions, mood modifiers, urgency levels, and enriched sentences.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import List, Optional
from backend.expression_recognition.models import FacialExpression


class UrgencyLevel(str, Enum):
    """Urgency level inferred from multimodal signs and non-manual intensity."""

    NORMAL = "NORMAL"
    HIGH = "HIGH"
    EMERGENCY = "EMERGENCY"


class SemanticMood(str, Enum):
    """Linguistic mood/intent modifier resulting from facial expressions."""

    DECLARATIVE = "DECLARATIVE"  # Standard statement (Neutral)
    INTERROGATIVE = "INTERROGATIVE"  # Question form (Raised brows)
    EMPHATIC = "EMPHATIC"  # Serious / intense emphasis (Furrowed brows)
    ENTHUSIASTIC = "ENTHUSIASTIC"  # Polite / happy agreement (Smiling)
    NEGATED = "NEGATED"  # Denial / refusal (Head shake)


@dataclass
class FusedSemanticToken:
    """A semantically enriched word token fusing manual sign and facial expression."""

    sign_gloss: str
    expression: FacialExpression
    sign_confidence: float
    expression_confidence: float
    fused_text: str
    intent_label: str
    semantic_mood: SemanticMood = SemanticMood.DECLARATIVE
    urgency_level: UrgencyLevel = UrgencyLevel.NORMAL
    punctuation: str = "."
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "sign_gloss": self.sign_gloss,
            "expression": self.expression.value,
            "sign_confidence": round(self.sign_confidence, 4),
            "expression_confidence": round(self.expression_confidence, 4),
            "fused_text": self.fused_text,
            "intent_label": self.intent_label,
            "semantic_mood": self.semantic_mood.value,
            "urgency_level": self.urgency_level.value,
            "punctuation": self.punctuation,
            "timestamp": round(self.timestamp, 2),
        }


@dataclass
class FusedSentence:
    """A complete multimodal sentence formed from fused semantic tokens."""

    tokens: List[FusedSemanticToken] = field(default_factory=list)
    formatted_sentence: str = ""
    dominant_intent: str = "STATEMENT"
    overall_urgency: UrgencyLevel = UrgencyLevel.NORMAL
    created_at: float = field(default_factory=time.time)

    @property
    def token_count(self) -> int:
        return len(self.tokens)

    @property
    def is_empty(self) -> bool:
        return len(self.tokens) == 0

    def to_dict(self) -> dict:
        return {
            "token_count": len(self.tokens),
            "formatted_sentence": self.formatted_sentence,
            "dominant_intent": self.dominant_intent,
            "overall_urgency": self.overall_urgency.value,
            "tokens": [t.to_dict() for t in self.tokens],
            "created_at": round(self.created_at, 2),
        }
