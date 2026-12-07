"""
Text-to-Speech (TTS) Voice Synthesis Data Models for Samvaad.

Represents speech requests, synthesis status, voice parameters, and playback telemetry.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Optional
import uuid


class VoiceGender(str, Enum):
    """Voice gender preference for audio synthesis."""

    FEMALE = "FEMALE"
    MALE = "MALE"


class PlaybackStatus(str, Enum):
    """Current status of the audio voice synthesizer."""

    IDLE = "IDLE"
    SPEAKING = "SPEAKING"
    PAUSED = "PAUSED"
    ERROR = "ERROR"


@dataclass
class SpeechRequest:
    """A single text-to-speech vocalization task."""

    text: str
    rate: int = 175
    volume: float = 0.90
    voice_gender: VoiceGender = VoiceGender.FEMALE
    request_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "text": self.text,
            "rate": self.rate,
            "volume": round(self.volume, 2),
            "voice_gender": self.voice_gender.value,
            "timestamp": round(self.timestamp, 2),
        }


@dataclass
class SpeechResult:
    """The outcome of a speech synthesis request."""

    request_id: str
    text: str
    status: PlaybackStatus
    duration_sec: float = 0.0
    error_message: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "text": self.text,
            "status": self.status.value,
            "duration_sec": round(self.duration_sec, 2),
            "error_message": self.error_message,
            "timestamp": round(self.timestamp, 2),
        }
