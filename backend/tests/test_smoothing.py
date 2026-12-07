"""
Unit and Integration Tests for Samvaad Temporal Smoothing Engine (Phase 6).
"""

import pytest
from backend.config.settings import SmoothingSettings
from backend.gesture_recognition.models import PredictionResult, SmoothedPrediction
from backend.gesture_recognition.smoother import TemporalSmoother


def create_mock_prediction(label: str, confidence: float = 0.90, is_uncertain: bool = False) -> PredictionResult:
    """Helper to generate a realistic PredictionResult with probability distribution."""
    if label == "No Hand Detected":
        return PredictionResult(
            label="No Hand Detected",
            confidence=0.0,
            is_uncertain=True,
            raw_class="None",
            raw_confidence=0.0,
            probabilities={},
        )

    probs = {label: confidence}
    other_classes = ["HELLO", "YES", "NO", "WATER"]
    remainder = max(0.0, 1.0 - confidence)
    others = [c for c in other_classes if c != label]
    for o in others:
        probs[o] = remainder / len(others)

    return PredictionResult(
        label="Uncertain" if is_uncertain else label,
        confidence=confidence,
        is_uncertain=is_uncertain,
        raw_class=label,
        raw_confidence=confidence,
        probabilities=probs,
    )


class TestTemporalSmoother:
    """Test anti-flickering, majority voting, and state transitions."""

    def test_single_frame_noise_filtered_out(self):
        """A single anomalous frame (e.g. 1 frame of 'NO' during 'HELLO') must NOT flip the stabilized sign."""
        smoother = TemporalSmoother(
            config=SmoothingSettings(window_size=7, stability_threshold=0.55),
            confidence_threshold=0.70,
        )

        # 1. Establish stable 'HELLO'
        for _ in range(5):
            pred = smoother.update(create_mock_prediction("HELLO", confidence=0.92))

        assert pred.stable_label == "HELLO"
        assert pred.is_stable is True

        # 2. Inject a 1-frame glitch 'NO'
        glitch_pred = smoother.update(create_mock_prediction("NO", confidence=0.85))
        assert glitch_pred.instant_label == "NO"
        # Smoothed output must STILL be 'HELLO' without flickering
        assert glitch_pred.stable_label == "HELLO"

        # 3. Resume 'HELLO'
        next_pred = smoother.update(create_mock_prediction("HELLO", confidence=0.92))
        assert next_pred.stable_label == "HELLO"

    def test_genuine_sign_transition(self):
        """Switching gesture steadily to 'YES' must cleanly transition after meeting stability threshold."""
        smoother = TemporalSmoother(
            config=SmoothingSettings(window_size=7, stability_threshold=0.55),
            confidence_threshold=0.70,
        )

        # 1. Establish stable 'HELLO'
        for _ in range(7):
            smoother.update(create_mock_prediction("HELLO", confidence=0.95))

        assert smoother._active_stable_label == "HELLO"

        # 2. Transition to 'YES'
        for _ in range(5):
            pred = smoother.update(create_mock_prediction("YES", confidence=0.94))

        assert pred.stable_label == "YES"
        assert pred.is_stable is True
        assert pred.stable_confidence >= 0.70

    def test_hand_absence_reset(self):
        """Removing hands from camera must transition cleanly to 'No Hand Detected'."""
        smoother = TemporalSmoother(
            config=SmoothingSettings(window_size=7, hand_absence_reset_frames=3),
            confidence_threshold=0.70,
        )

        for _ in range(5):
            smoother.update(create_mock_prediction("HELLO", confidence=0.90))

        assert smoother._active_stable_label == "HELLO"

        # 1st and 2nd empty frames (grace period)
        smoother.update(create_mock_prediction("No Hand Detected"))
        smoother.update(create_mock_prediction("No Hand Detected"))

        # 3rd empty frame -> Triggers reset
        reset_pred = smoother.update(create_mock_prediction("No Hand Detected"))
        assert reset_pred.stable_label == "No Hand Detected"
        assert reset_pred.is_stable is True

    def test_low_confidence_uncertain_handling(self):
        """Consistent low confidence must produce 'Uncertain' stabilized state."""
        smoother = TemporalSmoother(
            config=SmoothingSettings(window_size=7),
            confidence_threshold=0.75,
        )

        for _ in range(7):
            pred = smoother.update(create_mock_prediction("HELLO", confidence=0.55, is_uncertain=True))

        assert pred.stable_label == "Uncertain"
        assert pred.stable_confidence <= 0.75

    def test_reset_clears_history(self):
        smoother = TemporalSmoother()
        smoother.update(create_mock_prediction("HELLO", confidence=0.95))
        assert len(smoother._history) == 1

        smoother.reset()
        assert len(smoother._history) == 0
        assert smoother._active_stable_label == "No Hand Detected"
