"""
Conversation Context Manager for Samvaad.

Maintains multi-turn dialogue state, extracts conversational topics, coordinates
speaker turns, and provides context-grounded interpretation.
"""

import logging
import time
from typing import List, Optional, Tuple

from backend.config.settings import ConversationSettings
from backend.conversation.models import (
    DialogueTurn,
    SpeakerRole,
    ConversationTopic,
    ConversationState,
)
from backend.conversation.memory import ConversationMemory
from backend.conversation.disambiguator import ContextDisambiguator

logger = logging.getLogger(__name__)

# Ordered topic evaluation priority: Core needs & emergencies take precedence over polite modifiers
TOPIC_PRIORITY_ORDER = [
    (ConversationTopic.EMERGENCY_ASSISTANCE, {"HELP", "STOP", "DANGER", "EMERGENCY", "PAIN"}),
    (ConversationTopic.NEEDS_REQUEST, {"WATER", "FOOD", "BATHROOM", "MORE", "DRINK", "EAT"}),
    (ConversationTopic.GREETING, {"HELLO", "GOODBYE", "HI", "BYE", "HEY", "GREETINGS", "HELLO_WAVE"}),
    (ConversationTopic.COURTESY_CLOSING, {"THANK", "THANKS", "THANK_YOU", "PLEASE", "WELCOME", "APPRECIATE"}),
    (ConversationTopic.QUESTIONS_INQUIRY, {"HOW", "WHAT", "WHERE", "WHY", "WHO", "YOU"}),
]


class ConversationContextManager:
    """
    Tracks and coordinates multi-turn dialogue context and topic transitions.
    """

    def __init__(self, config: Optional[ConversationSettings] = None) -> None:
        self.config = config or ConversationSettings()
        self.memory = ConversationMemory(config=self.config)
        self.disambiguator = ContextDisambiguator()
        self._active_topic = ConversationTopic.GENERAL
        self._last_topic_update_time = time.time()

    @property
    def active_topic(self) -> ConversationTopic:
        """Current topic of the conversation."""
        # Auto-timeout topic if idle for longer than configured threshold
        if (time.time() - self._last_topic_update_time) > self.config.topic_timeout_sec:
            self._active_topic = ConversationTopic.GENERAL
        return self._active_topic

    def infer_topic(self, text: str, glosses: Optional[List[str]] = None) -> ConversationTopic:
        """
        Infer conversational topic from text or sign gloss tokens.
        """
        tokens = set((glosses or []))
        words_in_text = set(text.upper().replace("?", "").replace("!", "").replace(".", "").replace(",", "").split())
        all_words = tokens.union(words_in_text)

        for topic, keywords in TOPIC_PRIORITY_ORDER:
            if all_words.intersection(keywords):
                return topic

        return ConversationTopic.GENERAL

    def add_signer_turn(
        self,
        text: str,
        intent: str = "STATEMENT",
        glosses: Optional[List[str]] = None,
        is_question: bool = False,
    ) -> DialogueTurn:
        """
        Log a turn produced by the deaf/hard-of-hearing sign language user.
        """
        topic = self.infer_topic(text, glosses)
        if topic != ConversationTopic.GENERAL:
            self._active_topic = topic
            self._last_topic_update_time = time.time()

        turn = DialogueTurn(
            speaker=SpeakerRole.SIGNER,
            text=text,
            intent=intent,
            topic=self._active_topic,
            is_question=is_question or text.endswith("?"),
        )
        self.memory.add_turn(turn)
        return turn

    def add_partner_turn(
        self,
        text: str,
        is_question: Optional[bool] = None,
    ) -> DialogueTurn:
        """
        Log a turn spoken or typed by the hearing conversational partner.
        """
        is_q = is_question if is_question is not None else text.strip().endswith("?")
        topic = self.infer_topic(text)
        if topic != ConversationTopic.GENERAL:
            self._active_topic = topic
            self._last_topic_update_time = time.time()

        turn = DialogueTurn(
            speaker=SpeakerRole.PARTNER,
            text=text,
            intent="PARTNER_QUESTION" if is_q else "PARTNER_UTTERANCE",
            topic=self._active_topic,
            is_question=is_q,
        )
        self.memory.add_turn(turn)
        return turn

    def disambiguate_sign(self, sign_gloss: str) -> Tuple[str, str]:
        """
        Interpret a sign using active conversation history.
        """
        last_turn = self.memory.get_last_turn()
        return self.disambiguator.disambiguate_sign(
            sign_gloss=sign_gloss,
            active_topic=self.active_topic,
            last_turn=last_turn,
        )

    def get_recent_dialogue_formatted(self, limit: int = 4) -> List[str]:
        """
        Return formatted strings for display on HUD (e.g. '[Signer]: Water?').
        """
        turns = self.memory.get_history(limit)
        return [f"[{t.speaker.value.capitalize()}]: {t.text}" for t in turns]
