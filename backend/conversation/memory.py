"""
Conversation Memory and History Storage for Samvaad.

Maintains a structured FIFO log of dialogue turns, handles session persistence,
and supports transcript exports for accessibility review.
"""

import json
import logging
import time
from pathlib import Path
from typing import List, Optional

from backend.config.settings import ConversationSettings
from backend.conversation.models import DialogueTurn, SpeakerRole, ConversationState

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Manages historical dialogue turns and conversational state memory.
    """

    def __init__(self, config: Optional[ConversationSettings] = None) -> None:
        self.config = config or ConversationSettings()
        self.state = ConversationState()
        self.max_turns = self.config.max_history_turns

    def add_turn(self, turn: DialogueTurn) -> None:
        """
        Record a new conversational turn into dialogue memory.
        """
        self.state.turns.append(turn)
        if len(self.state.turns) > self.max_turns:
            self.state.turns.pop(0)

        self.state.last_activity_time = turn.timestamp
        logger.info(
            "Turn logged [%s -> %s]: '%s' (Topic: %s)",
            turn.turn_id,
            turn.speaker.value,
            turn.text,
            turn.topic.value,
        )

    def get_history(self, limit: int = 20) -> List[DialogueTurn]:
        """Return the most recent dialogue turns up to limit."""
        return self.state.turns[-limit:]

    def get_last_turn(self) -> Optional[DialogueTurn]:
        """Return the immediately preceding dialogue turn."""
        return self.state.turns[-1] if self.state.turns else None

    def get_last_partner_turn(self) -> Optional[DialogueTurn]:
        """Return the most recent turn spoken/typed by the conversational partner."""
        for turn in reversed(self.state.turns):
            if turn.speaker == SpeakerRole.PARTNER:
                return turn
        return None

    def get_last_signer_turn(self) -> Optional[DialogueTurn]:
        """Return the most recent turn produced by the sign language user."""
        for turn in reversed(self.state.turns):
            if turn.speaker == SpeakerRole.SIGNER:
                return turn
        return None

    def clear(self) -> None:
        """Clear active dialogue history."""
        self.state.turns.clear()
        self.state.pending_question = None
        self.state.clarification_pending = False
        logger.info("Conversation memory cleared.")

    def export_transcript_json(self, export_dir: str = "data/metadata") -> str:
        """
        Save the entire dialogue transcript to a JSON file.
        """
        path = Path(export_dir)
        path.mkdir(parents=True, exist_ok=True)
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        filename = path / f"dialogue_session_{self.state.session_id}_{timestamp_str}.json"

        data = self.state.to_dict()
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info("Dialogue transcript exported to %s", filename)
        return str(filename)
