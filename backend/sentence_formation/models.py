"""
Sentence Formation Data Models and Event Definitions for Samvaad.

Encapsulates individual committed words, active phrases, sentence lifecycle states,
and real-time linguistic stream events.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Dict, List, Optional
import uuid


class SentenceStatus(str, Enum):
    """Lifecycle status of a constructed sentence."""

    FORMING = "FORMING"  # Words are actively being appended
    COMPLETED = "COMPLETED"  # Committed via pause timeout or delimiter
    CLEARED = "CLEARED"  # Explicitly wiped by user reset


class SentenceEventType(str, Enum):
    """Types of sentence formation events emitted to the UI/TTS."""

    WORD_ADDED = "WORD_ADDED"
    WORD_UNDONE = "WORD_UNDONE"
    SENTENCE_COMMITTED = "SENTENCE_COMMITTED"
    SENTENCE_CLEARED = "SENTENCE_CLEARED"
    HOLDING = "HOLDING"


@dataclass
class BufferedWord:
    """An individual recognized word committed to the active sentence."""

    gloss: str  # e.g., "WATER", "HELLO", "PLEASE"
    display_text: str  # e.g., "Water", "Hello", "Please"
    confidence: float
    timestamp: float = field(default_factory=time.time)
    hold_duration_sec: float = 0.0
    category: str = "GENERAL"

    def to_dict(self) -> dict:
        return {
            "gloss": self.gloss,
            "display_text": self.display_text,
            "confidence": round(self.confidence, 4),
            "timestamp": round(self.timestamp, 2),
            "hold_duration_sec": round(self.hold_duration_sec, 2),
            "category": self.category,
        }


@dataclass
class Sentence:
    """A complete structured sentence formed from a sequence of words."""

    sentence_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    words: List[BufferedWord] = field(default_factory=list)
    raw_glosses: List[str] = field(default_factory=list)
    formatted_text: str = ""
    status: SentenceStatus = SentenceStatus.FORMING
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None

    @property
    def is_empty(self) -> bool:
        return len(self.words) == 0

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def duration_sec(self) -> float:
        end = self.completed_at or time.time()
        return max(0.0, end - self.created_at)

    def to_dict(self) -> dict:
        return {
            "sentence_id": self.sentence_id,
            "words": [w.to_dict() for w in self.words],
            "raw_glosses": self.raw_glosses,
            "formatted_text": self.formatted_text,
            "status": self.status.value,
            "word_count": len(self.words),
            "created_at": round(self.created_at, 2),
            "completed_at": round(self.completed_at, 2) if self.completed_at else None,
            "duration_sec": round(self.duration_sec, 2),
        }


@dataclass
class SentenceEvent:
    """Event emitted when the sentence formation state changes."""

    event_type: SentenceEventType
    word: Optional[BufferedWord] = None
    sentence: Optional[Sentence] = None
    message: str = ""
    timestamp: float = field(default_factory=time.time)
