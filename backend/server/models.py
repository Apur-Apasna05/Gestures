"""
Pydantic Data Models and Message Protocols for Samvaad Web Server.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ClientActionMessage(BaseModel):
    """Message received from web frontend client."""

    action: str  # e.g., "PARTNER_REPLY", "CLEAR_SENTENCE", "COMMIT_SENTENCE", "TOGGLE_TTS", "CHANGE_LANG"
    payload: Dict[str, str] = Field(default_factory=dict)


class PartnerReplyRequest(BaseModel):
    """Hearing partner reply input."""

    text: str
    is_question: bool = False


class TTSVoiceRequest(BaseModel):
    """Text-to-Speech vocalization request from UI."""

    text: str
    rate: Optional[int] = None
    volume: Optional[float] = None


class TelemetryBroadcast(BaseModel):
    """Live telemetry payload broadcast to connected web clients."""

    camera_fps: float = 0.0
    detected_hands: int = 0
    detected_faces: int = 0
    stable_sign: str = "No Hand Detected"
    sign_confidence: float = 0.0
    facial_expression: str = "Neutral"
    expression_confidence: float = 1.0
    fused_intent: str = "SIGN_IDLE"
    fused_text: str = ""
    fused_mood: str = "DECLARATIVE"
    urgency_level: str = "NORMAL"
    active_sentence: str = ""
    translated_speech: str = ""
    active_topic: str = "GENERAL"
    target_language: str = "ENGLISH"
    tts_active: bool = True
    tts_speaking: bool = False
    dialogue_history: List[str] = Field(default_factory=list)
