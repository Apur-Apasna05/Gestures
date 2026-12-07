"""
Sentence Formation State Machine and History Engine for Samvaad.

Coordinates word accumulation, linguistic structuring, undo/clear actions,
and sentence completion lifecycles.
"""

import logging
import time
from typing import List, Optional

from backend.config.settings import SentenceSettings
from backend.sentence_formation.models import (
    BufferedWord,
    Sentence,
    SentenceStatus,
    SentenceEvent,
    SentenceEventType,
)
from backend.sentence_formation.rules import format_gloss_sequence
from backend.sentence_formation.word_buffer import WordBuffer
from backend.vocabulary.registry import VocabularyRegistry, vocabulary_registry

logger = logging.getLogger(__name__)


class SentenceFormationEngine:
    """
    State machine managing real-time word tokens, active sentence construction, and history.
    """

    def __init__(
        self,
        config: Optional[SentenceSettings] = None,
        registry: Optional[VocabularyRegistry] = None,
    ) -> None:
        self.config = config or SentenceSettings()
        self.registry = registry or vocabulary_registry
        self.word_buffer = WordBuffer(config=self.config, registry=self.registry)

        self._active_sentence = Sentence()
        self._history: List[Sentence] = []
        self.max_history = 50

    @property
    def active_sentence(self) -> Sentence:
        """Current actively constructing sentence."""
        return self._active_sentence

    @property
    def history(self) -> List[Sentence]:
        """List of previously completed sentences."""
        return self._history

    def process_prediction(
        self,
        label: str,
        confidence: float,
        is_recognized: bool,
        current_time: Optional[float] = None,
    ) -> Optional[SentenceEvent]:
        """
        Ingest single-frame stabilized prediction and update sentence state.

        Args:
            label: Stabilized sign label.
            confidence: Confidence score.
            is_recognized: True if sign is valid and non-uncertain.
            current_time: Optional timestamp for deterministic testing.

        Returns:
            Optional[SentenceEvent] if state changed, otherwise None.
        """
        now = current_time if current_time is not None else time.time()
        emitted_word, is_timeout = self.word_buffer.update(
            label=label,
            confidence=confidence,
            is_recognized=is_recognized,
            current_time=now,
        )

        # 1. New Word Token Added
        if emitted_word is not None:
            if len(self._active_sentence.words) >= self.config.max_sentence_words:
                self.commit_sentence(current_time=now)

            self._active_sentence.words.append(emitted_word)
            self._active_sentence.raw_glosses.append(emitted_word.gloss)
            self._active_sentence.formatted_text = format_gloss_sequence(
                self._active_sentence.raw_glosses,
                auto_capitalize=self.config.auto_capitalize,
                auto_punctuate=self.config.auto_punctuate,
            )

            return SentenceEvent(
                event_type=SentenceEventType.WORD_ADDED,
                word=emitted_word,
                sentence=self._active_sentence,
                message=f"Added '{emitted_word.display_text}' to active sentence",
                timestamp=now,
            )

        # 2. Sentence Timeout Delimiter Reached
        if is_timeout and not self._active_sentence.is_empty:
            committed = self.commit_sentence(current_time=now)
            if committed:
                return SentenceEvent(
                    event_type=SentenceEventType.SENTENCE_COMMITTED,
                    sentence=committed,
                    message=f"Committed sentence: '{committed.formatted_text}'",
                    timestamp=now,
                )

        return None

    def undo_last_word(self) -> Optional[BufferedWord]:
        """
        Remove the most recently added word from the active sentence.
        """
        if self._active_sentence.is_empty:
            return None

        removed = self._active_sentence.words.pop()
        self._active_sentence.raw_glosses.pop()
        self._active_sentence.formatted_text = format_gloss_sequence(
            self._active_sentence.raw_glosses,
            auto_capitalize=self.config.auto_capitalize,
            auto_punctuate=self.config.auto_punctuate,
        )
        logger.info("Undid last word: '%s'", removed.gloss)
        return removed

    def clear_sentence(self) -> None:
        """
        Wipe the current active sentence buffer.
        """
        self._active_sentence = Sentence(status=SentenceStatus.CLEARED)
        self.word_buffer.reset()
        logger.info("Cleared active sentence buffer.")

    def commit_sentence(self, current_time: Optional[float] = None) -> Optional[Sentence]:
        """
        Finalize the active sentence and move it to history transcript.
        """
        if self._active_sentence.is_empty:
            return None

        now = current_time if current_time is not None else time.time()
        self._active_sentence.status = SentenceStatus.COMPLETED
        self._active_sentence.completed_at = now
        self._active_sentence.formatted_text = format_gloss_sequence(
            self._active_sentence.raw_glosses,
            auto_capitalize=self.config.auto_capitalize,
            auto_punctuate=self.config.auto_punctuate,
        )

        completed = self._active_sentence
        self._history.append(completed)
        if len(self._history) > self.max_history:
            self._history.pop(0)

        # Create fresh sentence
        self._active_sentence = Sentence()
        self.word_buffer.reset()

        logger.info("Sentence committed: '%s'", completed.formatted_text)
        return completed

    def get_recent_transcript(self, limit: int = 5) -> List[str]:
        """Return list of recent completed sentence strings."""
        return [s.formatted_text for s in self._history[-limit:] if s.formatted_text]
