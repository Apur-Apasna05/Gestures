"""
Unit and Integration Tests for Samvaad Word Buffer & Sentence Formation Engine (Phase 9).
"""

import pytest

from backend.config.settings import SentenceSettings
from backend.sentence_formation.models import (
    BufferedWord,
    Sentence,
    SentenceStatus,
    SentenceEventType,
)
from backend.sentence_formation.rules import format_gloss_sequence
from backend.sentence_formation.word_buffer import WordBuffer
from backend.sentence_formation.engine import SentenceFormationEngine


class TestLinguisticRules:
    """Test gloss-to-sentence text formatting and punctuation rules."""

    def test_basic_sentence_formatting(self):
        glosses = ["I_ME", "WATER", "PLEASE"]
        result = format_gloss_sequence(glosses, auto_capitalize=True, auto_punctuate=True)
        assert result == "I water please."

    def test_question_sentence_punctuation(self):
        glosses = ["YOU", "HOW"]
        result = format_gloss_sequence(glosses, auto_capitalize=True, auto_punctuate=True)
        assert result == "You how?"
        assert result.endswith("?")

    def test_emergency_sentence_punctuation(self):
        glosses = ["HELP", "STOP"]
        result = format_gloss_sequence(glosses, auto_capitalize=True, auto_punctuate=True)
        assert result == "Help stop!"
        assert result.endswith("!")

    def test_empty_gloss_list(self):
        assert format_gloss_sequence([]) == ""


class TestWordBuffer:
    """Test hold debouncing, latching, and pause detection."""

    def test_hold_debouncing_prevents_duplicate_tokens(self):
        """Holding a sign for 1.0 second (30 frames) must emit exactly ONE word token."""
        config = SentenceSettings(min_hold_duration_sec=0.30, word_pause_reset_sec=0.20)
        buffer = WordBuffer(config=config)

        emitted_words = []
        # Simulate 30 frames across 1.0 second
        for i in range(30):
            t = i * 0.033  # 33ms per frame
            word, _ = buffer.update(
                label="HELLO",
                confidence=0.95,
                is_recognized=True,
                current_time=t,
            )
            if word is not None:
                emitted_words.append(word)

        assert len(emitted_words) == 1
        assert emitted_words[0].gloss == "HELLO"
        assert emitted_words[0].confidence == 0.95

    def test_pause_unlatches_word_repetition(self):
        """Signing HELLO -> Resting (pause) -> Signing HELLO again produces TWO separate word tokens."""
        config = SentenceSettings(min_hold_duration_sec=0.20, word_pause_reset_sec=0.20)
        buffer = WordBuffer(config=config)

        emitted_words = []

        # 1. Sign HELLO for 0.3s (Frames 0-9)
        for i in range(10):
            t = i * 0.033
            w, _ = buffer.update(label="HELLO", confidence=0.90, is_recognized=True, current_time=t)
            if w:
                emitted_words.append(w)

        assert len(emitted_words) == 1

        # 2. Pause / Rest for 0.3s (Frames 10-19)
        for i in range(10, 20):
            t = i * 0.033
            w, _ = buffer.update(label="No Hand Detected", confidence=0.0, is_recognized=False, current_time=t)
            if w:
                emitted_words.append(w)

        assert len(emitted_words) == 1

        # 3. Sign HELLO again for 0.3s (Frames 20-29)
        for i in range(20, 30):
            t = i * 0.033
            w, _ = buffer.update(label="HELLO", confidence=0.92, is_recognized=True, current_time=t)
            if w:
                emitted_words.append(w)

        assert len(emitted_words) == 2
        assert emitted_words[1].gloss == "HELLO"

    def test_sentence_timeout_detection(self):
        """Resting for longer than sentence_timeout_sec signals a sentence boundary."""
        config = SentenceSettings(min_hold_duration_sec=0.20, sentence_timeout_sec=1.5)
        buffer = WordBuffer(config=config)

        # 1. Sign WATER
        for i in range(10):
            buffer.update(label="WATER", confidence=0.95, is_recognized=True, current_time=i * 0.033)

        # 2. Rest for 2.0s
        boundary_event = False
        for i in range(10, 70):
            t = i * 0.033
            _, is_timeout = buffer.update(label="No Hand Detected", confidence=0.0, is_recognized=False, current_time=t)
            if is_timeout:
                boundary_event = True
                break

        assert boundary_event is True


class TestSentenceFormationEngine:
    """Test state machine, word aggregation, undo, and commit operations."""

    def test_sequential_sentence_formation(self):
        config = SentenceSettings(min_hold_duration_sec=0.20, word_pause_reset_sec=0.20, sentence_timeout_sec=2.0)
        engine = SentenceFormationEngine(config=config)

        # 1. Sign I_ME
        for i in range(10):
            engine.process_prediction("I_ME", 0.95, True, current_time=i * 0.033)

        # Pause
        for i in range(10, 20):
            engine.process_prediction("No Hand Detected", 0.0, False, current_time=i * 0.033)

        # 2. Sign WATER
        for i in range(20, 30):
            engine.process_prediction("WATER", 0.92, True, current_time=i * 0.033)

        # Pause
        for i in range(30, 40):
            engine.process_prediction("No Hand Detected", 0.0, False, current_time=i * 0.033)

        # 3. Sign PLEASE
        for i in range(40, 50):
            engine.process_prediction("PLEASE", 0.98, True, current_time=i * 0.033)

        sentence = engine.active_sentence
        assert sentence.word_count == 3
        assert sentence.raw_glosses == ["I_ME", "WATER", "PLEASE"]
        assert sentence.formatted_text == "I water please."

    def test_undo_and_clear_operations(self):
        config = SentenceSettings(min_hold_duration_sec=0.10, word_pause_reset_sec=0.10)
        engine = SentenceFormationEngine(config=config)

        # Add 2 words
        for i in range(5):
            engine.process_prediction("HELLO", 0.90, True, current_time=i * 0.033)
        for i in range(5, 10):
            engine.process_prediction("No Hand Detected", 0.0, False, current_time=i * 0.033)
        for i in range(10, 15):
            engine.process_prediction("YES", 0.90, True, current_time=i * 0.033)

        assert engine.active_sentence.word_count == 2
        assert engine.active_sentence.formatted_text == "Hello yes."

        # Undo last word
        undone = engine.undo_last_word()
        assert undone is not None
        assert undone.gloss == "YES"
        assert engine.active_sentence.word_count == 1
        assert engine.active_sentence.formatted_text == "Hello."

        # Clear sentence
        engine.clear_sentence()
        assert engine.active_sentence.is_empty is True
        assert engine.active_sentence.formatted_text == ""

    def test_manual_and_timeout_commit(self):
        config = SentenceSettings(min_hold_duration_sec=0.10)
        engine = SentenceFormationEngine(config=config)

        for i in range(5):
            engine.process_prediction("THANK_YOU", 0.95, True, current_time=i * 0.033)

        assert engine.active_sentence.word_count == 1
        committed = engine.commit_sentence()

        assert committed is not None
        assert committed.formatted_text == "Thank you."
        assert len(engine.history) == 1
        assert engine.active_sentence.is_empty is True
        assert engine.get_recent_transcript() == ["Thank you."]
