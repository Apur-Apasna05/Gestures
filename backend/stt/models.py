"""
Speech-to-Text (STT) Data Models for Hearing Partner Audio Capture (Phase 20).
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Optional


class STTStatus(str, Enum):
    """Status of the Speech-to-Text audio listener."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    ERROR = "ERROR"


@dataclass
class STTTranscriptionResult:
    """Outcome of hearing partner spoken audio transcription."""

    transcribed_text: str
    is_final: bool
    confidence: float = 0.90
    language: str = "en"
    duration_sec: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "transcribed_text": self.transcribed_text,
            "is_final": self.is_final,
            "confidence": round(self.confidence, 3),
            "language": self.language,
            "duration_sec": round(self.duration_sec, 2),
            "timestamp": round(self.timestamp, 2),
        }
