"""
Unit and Integration Tests for Samvaad Conversation Context & Memory Module (Phase 13).
"""

import os
from pathlib import Path
import pytest

from backend.config.settings import ConversationSettings
from backend.conversation.models import (
    SpeakerRole,
    ConversationTopic,
    DialogueTurn,
    ConversationState,
)
from backend.conversation.memory import ConversationMemory
from backend.conversation.disambiguator import ContextDisambiguator
from backend.conversation.context_manager import ConversationContextManager


class TestConversationDataModels:
    """Test dialogue turn and conversation state models."""

    def test_dialogue_turn_model(self):
        turn = DialogueTurn(
            speaker=SpeakerRole.SIGNER,
            text="Water?",
            intent="ASK_FOR_WATER",
            topic=ConversationTopic.NEEDS_REQUEST,
            is_question=True,
        )
        assert turn.speaker == SpeakerRole.SIGNER
        assert turn.text == "Water?"
        assert turn.topic == ConversationTopic.NEEDS_REQUEST
        assert turn.is_question is True

        d = turn.to_dict()
        assert d["speaker"] == "SIGNER"
        assert d["text"] == "Water?"
        assert d["topic"] == "NEEDS_REQUEST"

    def test_conversation_state_model(self):
        state = ConversationState()
        assert state.active_topic == ConversationTopic.GENERAL
        assert state.total_turns == 0
        assert state.clarification_pending is False


class TestConversationMemory:
    """Test turn recording, history queries, and transcript persistence."""

    def test_memory_add_and_query(self):
        memory = ConversationMemory(ConversationSettings(max_history_turns=5))
        turn1 = DialogueTurn(speaker=SpeakerRole.SIGNER, text="Hello!")
        turn2 = DialogueTurn(speaker=SpeakerRole.PARTNER, text="Hi, how can I help you?", is_question=True)
        turn3 = DialogueTurn(speaker=SpeakerRole.SIGNER, text="Water please.")

        memory.add_turn(turn1)
        memory.add_turn(turn2)
        memory.add_turn(turn3)

        assert len(memory.get_history()) == 3
        assert memory.get_last_turn() == turn3
        assert memory.get_last_partner_turn() == turn2
        assert memory.get_last_signer_turn() == turn3

    def test_memory_max_history_limit(self):
        memory = ConversationMemory(ConversationSettings(max_history_turns=3))
        for i in range(5):
            memory.add_turn(DialogueTurn(speaker=SpeakerRole.SIGNER, text=f"Sign {i}"))

        assert len(memory.get_history()) == 3
        assert memory.get_history()[0].text == "Sign 2"
        assert memory.get_history()[-1].text == "Sign 4"

    def test_export_transcript_json(self, tmp_path):
        memory = ConversationMemory()
        memory.add_turn(DialogueTurn(speaker=SpeakerRole.SIGNER, text="Hello!"))
        memory.add_turn(DialogueTurn(speaker=SpeakerRole.PARTNER, text="Welcome."))

        export_file = memory.export_transcript_json(export_dir=str(tmp_path))
        assert os.path.exists(export_file)


class TestContextDisambiguator:
    """Test context-grounded sign disambiguation."""

    def test_disambiguate_more_after_water(self):
        last_turn = DialogueTurn(speaker=SpeakerRole.SIGNER, text="I want water.")
        text, intent = ContextDisambiguator.disambiguate_sign(
            sign_gloss="MORE",
            active_topic=ConversationTopic.NEEDS_REQUEST,
            last_turn=last_turn,
        )
        assert text == "More water, please."
        assert intent == "REQUEST_MORE_WATER"

    def test_disambiguate_yes_after_partner_question(self):
        last_turn = DialogueTurn(speaker=SpeakerRole.PARTNER, text="Are you ready?", is_question=True)
        text, intent = ContextDisambiguator.disambiguate_sign(
            sign_gloss="YES",
            active_topic=ConversationTopic.GENERAL,
            last_turn=last_turn,
        )
        assert text == "Yes, that is correct."
        assert intent == "AFFIRMATIVE_ANSWER"

    def test_disambiguate_no_after_partner_question(self):
        last_turn = DialogueTurn(speaker=SpeakerRole.PARTNER, text="Is this your coat?", is_question=True)
        text, intent = ContextDisambiguator.disambiguate_sign(
            sign_gloss="NO",
            active_topic=ConversationTopic.GENERAL,
            last_turn=last_turn,
        )
        assert text == "No, that is not correct."
        assert intent == "NEGATIVE_ANSWER"

    def test_disambiguate_help_in_emergency(self):
        text, intent = ContextDisambiguator.disambiguate_sign(
            sign_gloss="HELP",
            active_topic=ConversationTopic.EMERGENCY_ASSISTANCE,
            last_turn=None,
        )
        assert text == "I urgently need assistance!"
        assert intent == "URGENT_EMERGENCY_HELP"


class TestConversationContextManager:
    """Test multi-turn context coordination, topic transitions, and formatting."""

    def test_topic_inference(self):
        manager = ConversationContextManager()
        assert manager.infer_topic("Hello, nice to meet you.") == ConversationTopic.GREETING
        assert manager.infer_topic("I need water.") == ConversationTopic.NEEDS_REQUEST
        assert manager.infer_topic("Help me please!", glosses=["HELP"]) == ConversationTopic.EMERGENCY_ASSISTANCE
        assert manager.infer_topic("Thank you very much.") == ConversationTopic.COURTESY_CLOSING

    def test_multi_turn_dialogue_flow(self):
        manager = ConversationContextManager()
        manager.add_signer_turn("Hello!", glosses=["HELLO"])
        assert manager.active_topic == ConversationTopic.GREETING

        manager.add_partner_turn("How can I assist you?", is_question=True)
        assert manager.active_topic == ConversationTopic.QUESTIONS_INQUIRY

        manager.add_signer_turn("Water please.", glosses=["WATER"])
        assert manager.active_topic == ConversationTopic.NEEDS_REQUEST

        formatted = manager.get_recent_dialogue_formatted(3)
        assert len(formatted) == 3
        assert "[Signer]: Hello!" in formatted[0]
        assert "[Partner]: How can I assist you?" in formatted[1]
        assert "[Signer]: Water please." in formatted[2]
