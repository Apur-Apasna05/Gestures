"""
Conversation and Dialogue Context Data Models for Samvaad.

Represents speaker turns, conversational topics, dialogue history, and context states.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Dict, List, Optional
import uuid


class SpeakerRole(str, Enum):
    """Participant role in the multimodal conversation."""

    SIGNER = "SIGNER"  # The deaf/hard-of-hearing sign language user
    PARTNER = "PARTNER"  # The hearing conversational partner
    SYSTEM = "SYSTEM"  # Automated accessibility assistant notifications


class ConversationTopic(str, Enum):
    """Semantic topic category of the active conversational turn."""

    GENERAL = "GENERAL"
    GREETING = "GREETING"
    NEEDS_REQUEST = "NEEDS_REQUEST"
    EMERGENCY_ASSISTANCE = "EMERGENCY_ASSISTANCE"
    COURTESY_CLOSING = "COURTESY_CLOSING"
    QUESTIONS_INQUIRY = "QUESTIONS_INQUIRY"


@dataclass
class DialogueTurn:
    """A single conversational utterance/turn in the dialogue history."""

    speaker: SpeakerRole
    text: str
    intent: str = "STATEMENT"
    topic: ConversationTopic = ConversationTopic.GENERAL
    is_question: bool = False
    turn_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "turn_id": self.turn_id,
            "speaker": self.speaker.value,
            "text": self.text,
            "intent": self.intent,
            "topic": self.topic.value,
            "is_question": self.is_question,
            "timestamp": round(self.timestamp, 2),
            "metadata": self.metadata,
        }


@dataclass
class ConversationState:
    """Active runtime state of the dialogue session."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    active_topic: ConversationTopic = ConversationTopic.GENERAL
    turns: List[DialogueTurn] = field(default_factory=list)
    last_activity_time: float = field(default_factory=time.time)
    clarification_pending: bool = False
    pending_question: Optional[str] = None

    @property
    def total_turns(self) -> int:
        return len(self.turns)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "active_topic": self.active_topic.value,
            "total_turns": len(self.turns),
            "clarification_pending": self.clarification_pending,
            "pending_question": self.pending_question,
            "last_activity_time": round(self.last_activity_time, 2),
            "turns": [t.to_dict() for t in self.turns],
        }
