"""
Unit and Integration Tests for Samvaad Text-to-Speech (TTS) Voice Synthesis (Phase 15).
"""

import time
import pytest

from backend.config.settings import TTSSettings
from backend.tts.models import SpeechRequest, SpeechResult, PlaybackStatus, VoiceGender
from backend.tts.synthesizer import TextToSpeechSynthesizer
from backend.tts.audio_player import AsyncSpeechPlayer


class TestTTSDataModels:
    """Test speech request and result data models."""

    def test_speech_request_model(self):
        req = SpeechRequest(
            text="Hello world",
            rate=180,
            volume=0.95,
            voice_gender=VoiceGender.FEMALE,
        )
        assert req.text == "Hello world"
        assert req.rate == 180
        assert req.volume == 0.95
        assert req.voice_gender == VoiceGender.FEMALE
        d = req.to_dict()
        assert d["text"] == "Hello world"
        assert d["voice_gender"] == "FEMALE"

    def test_speech_result_model(self):
        res = SpeechResult(
            request_id="test1234",
            text="Water please.",
            status=PlaybackStatus.IDLE,
            duration_sec=0.85,
        )
        assert res.status == PlaybackStatus.IDLE
        assert res.duration_sec == 0.85
        d = res.to_dict()
        assert d["status"] == "IDLE"
        assert d["duration_sec"] == 0.85


class TestTextToSpeechSynthesizer:
    """Test synchronous synthesizer execution."""

    def test_synthesize_empty_text(self):
        synth = TextToSpeechSynthesizer()
        req = SpeechRequest(text="")
        res = synth.synthesize(req)
        assert res.duration_sec == 0.0

    def test_synthesize_valid_text(self):
        synth = TextToSpeechSynthesizer()
        req = SpeechRequest(text="Hello from Samvaad.")
        res = synth.synthesize(req)
        assert res.text == "Hello from Samvaad."
        assert res.duration_sec >= 0.0


class TestAsyncSpeechPlayer:
    """Test non-blocking asynchronous audio playback and queue management."""

    def test_async_speech_enqueue_and_drain(self):
        player = AsyncSpeechPlayer(config=TTSSettings(enabled=True))
        req_id = player.speak("Thank you very much.")
        assert req_id != ""

        # Wait briefly for worker thread to process
        time.sleep(0.3)
        assert player.last_spoken_text == "Thank you very much."
        player.stop()

    def test_async_speech_disabled(self):
        player = AsyncSpeechPlayer(config=TTSSettings(enabled=False))
        req_id = player.speak("This should not speak.")
        assert req_id == ""
        player.stop()
