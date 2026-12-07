"""
Speech-to-Text Transcription Engine for Hearing Partner Audio (Phase 20).
"""

import logging
import time
from typing import Callable, Optional

from backend.stt.models import STTStatus, STTTranscriptionResult

logger = logging.getLogger(__name__)


class SpeechToTextTranscriber:
    """
    Transcribes audio input from the hearing partner to enable two-way communication.
    """

    def __init__(self, callback: Optional[Callable[[STTTranscriptionResult], None]] = None) -> None:
        self.status = STTStatus.IDLE
        self.callback = callback
        self._is_active = False

    @property
    def is_listening(self) -> bool:
        return self._is_active

    def start_listening(self) -> None:
        """Start listening for hearing partner audio."""
        self._is_active = True
        self.status = STTStatus.LISTENING
        logger.info("STT listener started.")

    def stop_listening(self) -> None:
        """Stop listening for hearing partner audio."""
        self._is_active = False
        self.status = STTStatus.IDLE
        logger.info("STT listener stopped.")

    def process_audio_phrase(self, phrase_text: str, confidence: float = 0.92) -> STTTranscriptionResult:
        """
        Process a transcribed audio phrase and dispatch through listener callbacks.
        """
        self.status = STTStatus.TRANSCRIBING
        result = STTTranscriptionResult(
            transcribed_text=phrase_text.strip(),
            is_final=True,
            confidence=confidence,
            language="en",
        )

        if self.callback:
            try:
                self.callback(result)
            except Exception as e:
                logger.error("Error in STT callback handler: %s", e)

        self.status = STTStatus.LISTENING if self._is_active else STTStatus.IDLE
        logger.info("[STT Heard]: '%s'", result.transcribed_text)
        return result
