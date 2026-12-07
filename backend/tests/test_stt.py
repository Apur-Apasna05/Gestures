"""
Unit and Integration Tests for Speech-to-Text (STT) Hearing Partner Module (Phase 20).
"""

import pytest

from backend.stt.models import STTStatus, STTTranscriptionResult
from backend.stt.transcriber import SpeechToTextTranscriber
from backend.conversation.context_manager import ConversationContextManager
from backend.conversation.models import SpeakerRole


class TestSTTTranscriber:
    """Test STT transcription dispatcher and conversation integration."""

    def test_stt_transcription_result_model(self):
        res = STTTranscriptionResult(
            transcribed_text="Would you like some tea?",
            is_final=True,
            confidence=0.94,
        )
        assert res.transcribed_text == "Would you like some tea?"
        assert res.is_final is True
        d = res.to_dict()
        assert d["transcribed_text"] == "Would you like some tea?"
        assert d["confidence"] == 0.94

    def test_stt_lifecycle_and_callback(self):
        received_results = []
        transcriber = SpeechToTextTranscriber(callback=lambda r: received_results.append(r))

        assert transcriber.is_listening is False
        transcriber.start_listening()
        assert transcriber.is_listening is True

        res = transcriber.process_audio_phrase("Hello, nice to meet you.")
        assert len(received_results) == 1
        assert received_results[0].transcribed_text == "Hello, nice to meet you."

        transcriber.stop_listening()
        assert transcriber.is_listening is False

    def test_stt_integration_with_conversation_context(self):
        context_mgr = ConversationContextManager()
        transcriber = SpeechToTextTranscriber(
            callback=lambda r: context_mgr.add_partner_turn(r.transcribed_text)
        )

        transcriber.process_audio_phrase("Where would you like to go?")
        last_turn = context_mgr.memory.get_last_partner_turn()

        assert last_turn is not None
        assert last_turn.speaker == SpeakerRole.PARTNER
        assert last_turn.text == "Where would you like to go?"
        assert last_turn.is_question is True
