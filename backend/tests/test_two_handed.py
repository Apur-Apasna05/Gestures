"""
Unit and Integration Tests for Two-Handed Sign Language Module (Phase 18).
"""

import numpy as np
import pytest

from backend.hand_detection.models import LandmarkPoint, HandData, HandDetectionResult
from backend.two_handed.models import BimanualMetrics, TwoHandedPrediction
from backend.two_handed.geometry import BimanualGeometryExtractor
from backend.two_handed.classifier import TwoHandedSignClassifier


def create_test_hand(handedness: str, offset_x: float = 0.0) -> HandData:
    """Helper to create test HandData with specific x offset."""
    landmarks = [
        LandmarkPoint(x=0.5 + offset_x, y=0.5, z=0.0)
        for _ in range(21)
    ]
    # Set distinct wrist, index tip, thumb tip, and MCP landmarks
    landmarks[0] = LandmarkPoint(x=0.4 + offset_x, y=0.8, z=0.0)  # Wrist
    landmarks[4] = LandmarkPoint(x=0.45 + offset_x, y=0.4, z=0.0)  # Thumb Tip
    landmarks[5] = LandmarkPoint(x=0.5 + offset_x, y=0.5, z=0.0)  # Index MCP
    landmarks[8] = LandmarkPoint(x=0.5 + offset_x, y=0.2, z=0.0)  # Index Tip
    landmarks[17] = LandmarkPoint(x=0.6 + offset_x, y=0.5, z=0.0) # Pinky MCP

    return HandData(handedness=handedness, confidence=0.95, landmarks=landmarks)


class TestBimanualGeometryExtractor:
    """Test geometric metric extraction between 2 hands."""

    def test_single_hand_returns_none(self):
        hand = create_test_hand("Right")
        result = HandDetectionResult(hands=[hand])
        metrics = BimanualGeometryExtractor.extract_metrics(result)
        assert metrics is None

    def test_two_hands_metric_calculation(self):
        hand_l = create_test_hand("Left", offset_x=-0.1)
        hand_r = create_test_hand("Right", offset_x=0.1)
        result = HandDetectionResult(hands=[hand_l, hand_r])

        metrics = BimanualGeometryExtractor.extract_metrics(result)
        assert metrics is not None
        assert metrics.inter_wrist_distance > 0.0
        assert metrics.inter_index_tip_distance > 0.0
        assert metrics.both_hands_present is True


class TestTwoHandedSignClassifier:
    """Test classification of bimanual sign postures."""

    def test_single_hand_classification(self):
        classifier = TwoHandedSignClassifier()
        hand = create_test_hand("Right")
        result = HandDetectionResult(hands=[hand])
        pred = classifier.classify(result)
        assert pred.is_two_handed is False

    def test_namaste_two_handed_classification(self):
        classifier = TwoHandedSignClassifier()
        # Create touching hands with opposing palm normals
        hand_l = create_test_hand("Left", offset_x=0.0)
        hand_r = create_test_hand("Right", offset_x=0.02)
        # Manually set fingertips touching
        hand_l.landmarks[8] = LandmarkPoint(x=0.50, y=0.30, z=0.0)
        hand_r.landmarks[8] = LandmarkPoint(x=0.51, y=0.30, z=0.0)

        result = HandDetectionResult(hands=[hand_l, hand_r])
        pred = classifier.classify(result)
        assert pred.is_two_handed is True
        assert pred.confidence > 0.70
