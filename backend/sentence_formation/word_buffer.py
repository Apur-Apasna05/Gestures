"""
Word Buffer, Hold Debouncing, and Pause Detection for Samvaad.

Accumulates real-time gesture streams, prevents duplicate word firing during
sustained hand holds, tracks pauses between words, and detects sentence delimiters.
"""

import logging
import time
from typing import Optional, Tuple

from backend.config.settings import SentenceSettings
from backend.sentence_formation.models import BufferedWord
from backend.vocabulary.registry import VocabularyRegistry, vocabulary_registry

logger = logging.getLogger(__name__)


class WordBuffer:
    """
    Debounces continuous sign predictions and detects word / sentence boundaries.
    """

    def __init__(
        self,
        config: Optional[SentenceSettings] = None,
        registry: Optional[VocabularyRegistry] = None,
    ) -> None:
        self.config = config or SentenceSettings()
        self.registry = registry or vocabulary_registry

        self.min_hold_sec = self.config.min_hold_duration_sec
        self.pause_reset_sec = self.config.word_pause_reset_sec
        self.sentence_timeout_sec = self.config.sentence_timeout_sec

        self._candidate_label: Optional[str] = None
        self._candidate_start_time: float = 0.0
        self._candidate_conf_sum: float = 0.0
        self._candidate_frame_count: int = 0
        self._is_latched: bool = False

        self._last_active_time: float = 0.0
        self._pause_start_time: Optional[float] = None
        self._has_pending_sentence: bool = False

    def reset(self) -> None:
        """Reset internal buffer state."""
        self._candidate_label = None
        self._candidate_start_time = 0.0
        self._candidate_conf_sum = 0.0
        self._candidate_frame_count = 0
        self._is_latched = False
        self._last_active_time = 0.0
        self._pause_start_time = None
        self._has_pending_sentence = False

    def update(
        self,
        label: str,
        confidence: float,
        is_recognized: bool,
        current_time: Optional[float] = None,
    ) -> Tuple[Optional[BufferedWord], bool]:
        """
        Process a single frame prediction and return new words or sentence timeouts.

        Args:
            label: Stabilized sign label.
            confidence: Recognition confidence score.
            is_recognized: True if label is a valid recognized sign word.
            current_time: Optional mock timestamp for testing.

        Returns:
            Tuple[Optional[BufferedWord], bool]:
                - BufferedWord if a new word was registered, else None.
                - bool indicating if a sentence timeout boundary was reached.
        """
        now = current_time if current_time is not None else time.time()
        emitted_word: Optional[BufferedWord] = None
        sentence_timeout: bool = False

        # Case 1: Active Recognized Sign
        if is_recognized and label not in ("No Hand Detected", "Uncertain", "Stationary", "Model Not Loaded"):
            self._pause_start_time = None

            if label == self._candidate_label:
                # Same sign continued
                self._candidate_conf_sum += confidence
                self._candidate_frame_count += 1
                hold_duration = now - self._candidate_start_time

                # Check if hold duration met and not yet latched
                if not self._is_latched and hold_duration >= self.min_hold_sec:
                    avg_conf = self._candidate_conf_sum / max(1, self._candidate_frame_count)
                    word_entry = self.registry.get_word(label)
                    display_text = word_entry.display_text if word_entry else label.capitalize()
                    category = word_entry.category.value if word_entry else "GENERAL"

                    emitted_word = BufferedWord(
                        gloss=label,
                        display_text=display_text,
                        confidence=avg_conf,
                        timestamp=now,
                        hold_duration_sec=hold_duration,
                        category=category,
                    )
                    self._is_latched = True
                    self._last_active_time = now
                    self._has_pending_sentence = True
                    logger.info("Word committed to buffer: '%s' (Hold: %.2fs)", label, hold_duration)

            else:
                # New distinct sign started
                self._candidate_label = label
                self._candidate_start_time = now
                self._candidate_conf_sum = confidence
                self._candidate_frame_count = 1
                self._is_latched = False
                self._last_active_time = now

        # Case 2: Neutral / Rest / Hand Absence
        else:
            if self._pause_start_time is None:
                self._pause_start_time = now

            pause_duration = now - self._pause_start_time

            # Inter-word pause reached -> unlatch to allow repeating the same sign
            if pause_duration >= self.pause_reset_sec:
                self._candidate_label = None
                self._is_latched = False

            # Sentence boundary timeout reached
            if (
                self._has_pending_sentence
                and self._last_active_time > 0.0
                and (now - self._last_active_time) >= self.sentence_timeout_sec
            ):
                sentence_timeout = True
                self._has_pending_sentence = False
                self._last_active_time = 0.0
                logger.info("Sentence pause timeout reached (%.2fs)", pause_duration)

        return emitted_word, sentence_timeout
