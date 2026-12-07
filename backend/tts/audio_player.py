"""
Asynchronous Audio Player and Speech Queue for Samvaad.

Dispatches speech requests on a background worker thread so the camera feed and
inference pipeline run smoothly at full frame rate without blocking.
"""

import logging
import queue
import threading
import time
from typing import Optional

from backend.config.settings import TTSSettings
from backend.tts.models import SpeechRequest, SpeechResult, PlaybackStatus
from backend.tts.synthesizer import TextToSpeechSynthesizer

logger = logging.getLogger(__name__)


class AsyncSpeechPlayer:
    """
    Non-blocking background audio worker managing an asynchronous speech queue.
    """

    def __init__(self, config: Optional[TTSSettings] = None) -> None:
        self.config = config or TTSSettings()
        self.synthesizer = TextToSpeechSynthesizer(config=self.config)
        self._queue: queue.Queue[SpeechRequest] = queue.Queue()
        self._is_running = True
        self._is_speaking = False
        self._last_spoken_text = ""
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    @property
    def is_speaking(self) -> bool:
        """True if speech synthesis audio is currently playing."""
        return self._is_speaking

    @property
    def last_spoken_text(self) -> str:
        """The most recently vocalized sentence."""
        return self._last_spoken_text

    def speak(
        self,
        text: str,
        rate: Optional[int] = None,
        volume: Optional[float] = None,
    ) -> str:
        """
        Enqueue a sentence for asynchronous background vocalization.

        Args:
            text: Sentence string to vocalize.
            rate: Optional override for speech rate (words per minute).
            volume: Optional override for volume [0.0, 1.0].

        Returns:
            str: Request ID.
        """
        if not self.config.enabled or not text or not text.strip():
            return ""

        req = SpeechRequest(
            text=text.strip(),
            rate=rate or self.config.speech_rate,
            volume=volume or self.config.volume,
        )
        self._queue.put(req)
        logger.debug("Enqueued TTS request [%s]: '%s'", req.request_id, req.text)
        return req.request_id

    def _worker_loop(self) -> None:
        """Background worker consuming speech requests from the queue."""
        while self._is_running:
            try:
                request = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            self._is_speaking = True
            self._last_spoken_text = request.text
            try:
                self.synthesizer.synthesize(request)
            except Exception as e:
                logger.error("Error in speech worker thread: %s", e)
            finally:
                self._is_speaking = False
                self._queue.task_done()

    def stop(self) -> None:
        """Shutdown the background speech worker thread cleanly."""
        self._is_running = False
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        logger.info("AsyncSpeechPlayer stopped.")
