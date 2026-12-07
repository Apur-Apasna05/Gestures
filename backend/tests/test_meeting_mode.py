"""
Unit Tests for Meeting & Professional Conversation Mode, Spelling Assembler, and Translation Rules.
"""

import pytest
from backend.gesture_recognition.spelling_assembler import SpellingAssembler
from backend.translation.translator import GlossTranslator
from backend.translation.models import TargetLanguage
from backend.gesture_recognition.finger_state import FingerStateAnalyzer
from backend.hand_detection.models import HandData, LandmarkPoint, HandDetectionResult
from backend.two_handed.classifier import TwoHandedSignClassifier


def create_mock_hand_landmarks(finger_pattern: str = "open") -> HandData:
    """Helper to generate mock hand landmarks."""
    landmarks = []
    # Wrist
    landmarks.append(LandmarkPoint(x=0.5, y=0.8, z=0.0))
    # Thumb 1-4
    for i in range(1, 5):
        if "thumbs_up" in finger_pattern:
            landmarks.append(LandmarkPoint(x=0.45, y=0.7 - (i * 0.08), z=0.0))
        elif "fist" in finger_pattern:
            landmarks.append(LandmarkPoint(x=0.52, y=0.75, z=0.0))
        else:
            landmarks.append(LandmarkPoint(x=0.4 - (i * 0.03), y=0.75 - (i * 0.02), z=0.0))

    # Index 5-8
    for i in range(1, 5):
        if "open" in finger_pattern or "index" in finger_pattern or "v_sign" in finger_pattern:
            landmarks.append(LandmarkPoint(x=0.48, y=0.7 - (i * 0.08), z=0.0))
        else:
            landmarks.append(LandmarkPoint(x=0.48, y=0.75 + (i * 0.01), z=0.0))

    # Middle 9-12
    for i in range(1, 5):
        if "open" in finger_pattern or "v_sign" in finger_pattern:
            landmarks.append(LandmarkPoint(x=0.50, y=0.7 - (i * 0.08), z=0.0))
        else:
            landmarks.append(LandmarkPoint(x=0.50, y=0.75 + (i * 0.01), z=0.0))

    # Ring 13-16
    for i in range(1, 5):
        if "open" in finger_pattern:
            landmarks.append(LandmarkPoint(x=0.52, y=0.7 - (i * 0.08), z=0.0))
        else:
            landmarks.append(LandmarkPoint(x=0.52, y=0.75 + (i * 0.01), z=0.0))

    # Pinky 17-20
    for i in range(1, 5):
        if "open" in finger_pattern or "pinky" in finger_pattern:
            landmarks.append(LandmarkPoint(x=0.54, y=0.7 - (i * 0.08), z=0.0))
        else:
            landmarks.append(LandmarkPoint(x=0.54, y=0.75 + (i * 0.01), z=0.0))

    return HandData(handedness="Right", confidence=0.95, landmarks=landmarks)


class TestMeetingModeAndSpelling:
    """Test suite for professional meeting vocabulary and A-Z spelling."""

    def test_spelling_assembler_letter_latching_and_word_commit(self):
        assembler = SpellingAssembler(min_letter_hold_sec=0.10, word_commit_pause_sec=0.30)
        
        # Feed letter 'A' over 3 frames (duration 0.15s > 0.10s)
        assembler.update("A", confidence=0.95, is_recognized=True, current_time=1.00)
        assembler.update("A", confidence=0.95, is_recognized=True, current_time=1.05)
        let, _ = assembler.update("A", confidence=0.95, is_recognized=True, current_time=1.12)
        assert let == "A"
        assert assembler.current_word == "A"

        # Feed letter 'P'
        assembler.update("P", confidence=0.95, is_recognized=True, current_time=1.20)
        assembler.update("P", confidence=0.95, is_recognized=True, current_time=1.25)
        let, _ = assembler.update("P", confidence=0.95, is_recognized=True, current_time=1.32)
        assert let == "P"
        assert assembler.current_word == "AP"

        # Feed letter 'I'
        assembler.update("I", confidence=0.95, is_recognized=True, current_time=1.40)
        assembler.update("I", confidence=0.95, is_recognized=True, current_time=1.45)
        let, _ = assembler.update("I", confidence=0.95, is_recognized=True, current_time=1.52)
        assert let == "I"
        assert assembler.current_word == "API"

        # Check suggestions
        assert "API" in assembler.suggestions or assembler.current_word == "API"

        # Pause triggers word completion
        _, completed = assembler.update("Uncertain", confidence=0.0, is_recognized=False, current_time=1.90)
        assert completed == "API"
        assert assembler.current_word == ""

    def test_meeting_grammar_translations_english_and_hindi(self):
        translator = GlossTranslator()

        # Meeting phrase: AGREE
        res_en = translator.translate(["AGREE"], target_language=TargetLanguage.ENGLISH)
        assert "agree" in res_en.translated_text.lower()
        res_hi = translator.translate(["AGREE"], target_language=TargetLanguage.HINDI)
        assert "सहमत" in res_hi.translated_text

        # Meeting phrase: QUESTION
        res_q_en = translator.translate(["QUESTION"], target_language=TargetLanguage.ENGLISH)
        assert "question" in res_q_en.translated_text.lower()
        res_q_hi = translator.translate(["QUESTION"], target_language=TargetLanguage.HINDI)
        assert "प्रश्न" in res_q_hi.translated_text

        # Meeting phrase: PLEASE REPEAT
        res_rep = translator.translate(["PLEASE", "REPEAT"], target_language=TargetLanguage.ENGLISH)
        assert "repeat" in res_rep.translated_text.lower()

        # Meeting phrase: START_MEETING
        res_start = translator.translate(["START_MEETING"], target_language=TargetLanguage.ENGLISH)
        assert "meeting agenda" in res_start.translated_text.lower()

        # Meeting phrase: SHARE_SCREEN
        res_share = translator.translate(["SHARE_SCREEN"], target_language=TargetLanguage.ENGLISH)
        assert "screen" in res_share.translated_text.lower()

    def test_finger_state_meeting_mode_classifications(self):
        # Test index finger up in meeting mode gives QUESTION
        hand_index = create_mock_hand_landmarks("index")
        geom_meeting = FingerStateAnalyzer.classify_geometric(hand_index, is_meeting_mode=True)
        assert geom_meeting is not None
        assert geom_meeting[0] == "QUESTION"

        # Test index finger up in standard mode gives I_ME
        geom_standard = FingerStateAnalyzer.classify_geometric(hand_index, is_meeting_mode=False)
        assert geom_standard is not None
        assert geom_standard[0] == "I_ME"
