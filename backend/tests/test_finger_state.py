"""
Unit Tests for Biomechanical FingerStateAnalyzer (Geometric Sign Recognition).
"""

import pytest
import numpy as np

from backend.hand_detection.models import LandmarkPoint, HandData, HandDetectionResult
from backend.gesture_recognition.finger_state import FingerStateAnalyzer, FingerState
from backend.gesture_recognition.classifier import StaticGestureClassifier


def create_hand_with_finger_states(
    thumb: bool = True,
    index: bool = True,
    middle: bool = True,
    ring: bool = True,
    pinky: bool = True,
) -> HandData:
    """Helper to generate mock HandData with custom finger extensions."""
    lms = [LandmarkPoint(x=0.5, y=0.8, z=0.0) for _ in range(21)]
    lms[0] = LandmarkPoint(x=0.5, y=0.8, z=0.0)  # Wrist

    # Thumb
    lms[2] = LandmarkPoint(x=0.40, y=0.70, z=0.0)
    lms[4] = LandmarkPoint(x=0.30 if thumb else 0.42, y=0.50 if thumb else 0.68, z=0.0)

    # Index
    lms[5] = LandmarkPoint(x=0.45, y=0.65, z=0.0)
    lms[6] = LandmarkPoint(x=0.45, y=0.55, z=0.0)
    lms[8] = LandmarkPoint(x=0.45, y=0.35 if index else 0.68, z=0.0)

    # Middle
    lms[9] = LandmarkPoint(x=0.50, y=0.63, z=0.0)
    lms[10] = LandmarkPoint(x=0.50, y=0.52, z=0.0)
    lms[12] = LandmarkPoint(x=0.50, y=0.32 if middle else 0.68, z=0.0)

    # Ring
    lms[13] = LandmarkPoint(x=0.55, y=0.65, z=0.0)
    lms[14] = LandmarkPoint(x=0.55, y=0.55, z=0.0)
    lms[16] = LandmarkPoint(x=0.55, y=0.35 if ring else 0.68, z=0.0)

    # Pinky
    lms[17] = LandmarkPoint(x=0.60, y=0.68, z=0.0)
    lms[18] = LandmarkPoint(x=0.60, y=0.58, z=0.0)
    lms[20] = LandmarkPoint(x=0.60, y=0.38 if pinky else 0.70, z=0.0)

    return HandData(handedness="Right", confidence=0.98, landmarks=lms)


class TestFingerStateAnalyzer:
    """Test anatomical finger state extraction and geometric classification."""

    def test_open_five_fingers_classified_as_hello(self):
        hand = create_hand_with_finger_states(True, True, True, True, True)
        res = FingerStateAnalyzer.classify_geometric(hand)
        assert res is not None
        label, conf = res
        assert label == "HELLO"
        assert conf >= 0.90

    def test_three_fingers_classified_as_water(self):
        hand = create_hand_with_finger_states(False, True, True, True, False)
        res = FingerStateAnalyzer.classify_geometric(hand)
        assert res is not None
        label, conf = res
        assert label == "WATER"
        assert conf >= 0.90

    def test_two_fingers_classified_as_no(self):
        hand = create_hand_with_finger_states(False, True, True, False, False)
        res = FingerStateAnalyzer.classify_geometric(hand)
        assert res is not None
        label, conf = res
        assert label == "NO"
        assert conf >= 0.90

    def test_single_index_classified_as_ime(self):
        hand = create_hand_with_finger_states(False, True, False, False, False)
        res = FingerStateAnalyzer.classify_geometric(hand)
        assert res is not None
        label, conf = res
        assert label == "I_ME"
        assert conf >= 0.90

    def test_pinky_alone_classified_as_bathroom(self):
        hand = create_hand_with_finger_states(False, False, False, False, True)
        res = FingerStateAnalyzer.classify_geometric(hand)
        assert res is not None
        label, conf = res
        assert label == "BATHROOM"
        assert conf >= 0.90
