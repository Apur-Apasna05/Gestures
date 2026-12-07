"""
Unit and Integration Tests for Continuous Sign Boundary Segmentation (Phase 21).
"""

import time
import numpy as np
import pytest

from backend.hand_detection.models import LandmarkPoint, HandData, HandDetectionResult
from backend.segmentation.models import KinematicPhase, SignBoundaryEvent
from backend.segmentation.boundary_detector import SignBoundaryDetector


def create_hand_at_pos(x: float, y: float, z: float = 0.0) -> HandDetectionResult:
    """Helper to create HandDetectionResult at given coordinate."""
    landmarks = [LandmarkPoint(x=x, y=y, z=z) for _ in range(21)]
    hand = HandData(handedness="Right", confidence=0.95, landmarks=landmarks)
    return HandDetectionResult(hands=[hand])


class TestSignBoundaryDetector:
    """Test kinematic boundary and phase detection."""

    def test_detector_initialization_and_empty_frame(self):
        detector = SignBoundaryDetector()
        event = detector.update(None)
        assert event.is_boundary is False
        assert event.phase == KinematicPhase.RETRACTION

    def test_stroke_and_hold_phases(self):
        detector = SignBoundaryDetector(velocity_hold_threshold=0.05, velocity_stroke_threshold=0.10)

        # 1. Simulate fast movement (Stroke)
        t0 = time.time()
        for i in range(5):
            hand_res = create_hand_at_pos(x=0.1 * i, y=0.1 * i)
            event = detector.update(hand_res)
            time.sleep(0.01)

        # 2. Simulate stationary hold (Target Hold)
        for _ in range(4):
            hand_hold = create_hand_at_pos(x=0.5, y=0.5)
            event = detector.update(hand_hold)
            time.sleep(0.01)

        assert event.phase in (KinematicPhase.HOLD, KinematicPhase.COARTICULATION)
