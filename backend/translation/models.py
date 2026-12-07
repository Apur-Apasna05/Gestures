"""
Natural Language Generation and Translation Data Models for Samvaad.

Represents translation requests, target language enums, linguistic styles, and translated results.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import List, Optional


class TargetLanguage(str, Enum):
    """Supported target spoken languages for sign-to-speech translation."""

    ENGLISH = "ENGLISH"
    HINDI = "HINDI"


class LinguisticStyle(str, Enum):
    """Tone and formality style of the generated natural language translation."""

    CASUAL = "CASUAL"
    POLITE = "POLITE"
    FORMAL = "FORMAL"


@dataclass
class TranslationResult:
    """The outcome of sign gloss sequence translation into natural spoken language."""

    source_glosses: List[str]
    raw_gloss_text: str
    target_language: TargetLanguage
    translated_text: str
    confidence: float = 1.0
    matched_rule: str = "DEFAULT_TRANSFORM"
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "source_glosses": self.source_glosses,
            "raw_gloss_text": self.raw_gloss_text,
            "target_language": self.target_language.value,
            "translated_text": self.translated_text,
            "confidence": round(self.confidence, 4),
            "matched_rule": self.matched_rule,
            "timestamp": round(self.timestamp, 2),
        }
