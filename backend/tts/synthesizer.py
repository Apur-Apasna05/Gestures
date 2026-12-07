"""
Text-to-Speech Voice Synthesizer for Samvaad.

Interfaces with offline TTS engines (pyttsx3 / Windows SAPI) to generate clear,
natural-sounding spoken audio from translated sign language text.
"""

import logging
import time
from typing import Optional

from backend.config.settings import TTSSettings
from backend.tts.models import SpeechRequest, SpeechResult, PlaybackStatus, VoiceGender

logger = logging.getLogger(__name__)


class TextToSpeechSynthesizer:
    """
    Offline Text-to-Speech synthesizer with volume, rate, and voice profile controls.
    """

    def __init__(self, config: Optional[TTSSettings] = None) -> None:
        self.config = config or TTSSettings()
        self._engine = None
        self._is_available = False
        self._initialize_engine()

    def _initialize_engine(self) -> None:
        """Initialize the pyttsx3 engine safely."""
        try:
            import pyttsx3

            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.config.speech_rate)
            self._engine.setProperty("volume", self.config.volume)

            # Select voice by gender preference if available
            voices = self._engine.getProperty("voices")
            if voices:
                target_gender = self.config.voice_gender.lower()
                for v in voices:
                    if target_gender in getattr(v, "name", "").lower() or target_gender in getattr(v, "id", "").lower():
                        self._engine.setProperty("voice", v.id)
                        break

            self._is_available = True
            logger.info("TextToSpeechSynthesizer initialized successfully with pyttsx3 engine.")
        except Exception as e:
            logger.warning("TTS Engine initialization note: %s. Synthesizer will operate in simulation mode.", e)
            self._engine = None
            self._is_available = False

    @property
    def is_available(self) -> bool:
        """True if the TTS engine is initialized and ready to vocalize."""
        return self._is_available

    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        """
        Synthesize text into audible speech synchronously.

        Args:
            request: SpeechRequest containing text and voice parameters.

        Returns:
            SpeechResult with duration and playback status.
        """
        if not request.text or not request.text.strip():
            return SpeechResult(
                request_id=request.request_id,
                text="",
                status=PlaybackStatus.IDLE,
                duration_sec=0.0,
            )

        t_start = time.perf_counter()

        if self._is_available and self._engine is not None:
            try:
                self._engine.setProperty("rate", request.rate)
                self._engine.setProperty("volume", request.volume)
                self._engine.say(request.text)
                self._engine.runAndWait()
                duration = time.perf_counter() - t_start
                return SpeechResult(
                    request_id=request.request_id,
                    text=request.text,
                    status=PlaybackStatus.IDLE,
                    duration_sec=duration,
                )
            except Exception as e:
                logger.error("TTS playback error: %s", e)
                return SpeechResult(
                    request_id=request.request_id,
                    text=request.text,
                    status=PlaybackStatus.ERROR,
                    duration_sec=0.0,
                    error_message=str(e),
                )
        else:
            # Simulated audio playback for testing / headless environments
            simulated_duration = max(0.2, len(request.text) * 0.05)
            logger.info("[TTS Vocalization]: '%s' (Simulated %.2fs)", request.text, simulated_duration)
            return SpeechResult(
                request_id=request.request_id,
                text=request.text,
                status=PlaybackStatus.IDLE,
                duration_sec=simulated_duration,
            )
