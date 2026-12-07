"""
Unit and Integration Tests for Samvaad Facial Expression Recognition (Phase 11).
"""

import pytest

from backend.config.settings import ExpressionSettings
from backend.face_detection.models import (
    FaceLandmarkPoint,
    NonManualFeatures,
    FaceData,
    FaceDetectionResult,
)
from backend.expression_recognition.models import (
    FacialExpression,
    ExpressionResult,
    SmoothedExpression,
)
from backend.expression_recognition.formatter import get_cautious_description
from backend.expression_recognition.classifier import FacialExpressionClassifier
from backend.expression_recognition.smoother import ExpressionSmoother


def create_mock_face_result(features: NonManualFeatures) -> FaceDetectionResult:
    """Helper to create a FaceDetectionResult with custom NonManualFeatures."""
    face = FaceData(landmarks=[], confidence=1.0, features=features)
    return FaceDetectionResult(faces=[face], inference_time_ms=5.0)


class TestExpressionDataModels:
    """Test expression enums and data containers."""

    def test_expression_enum_values(self):
        assert FacialExpression.NEUTRAL.value == "NEUTRAL"
        assert FacialExpression.QUESTIONING.value == "QUESTIONING"
        assert FacialExpression.POLITE_SMILING.value == "POLITE_SMILING"
        assert FacialExpression.INTENSE_CONFUSED.value == "INTENSE_CONFUSED"
        assert FacialExpression.SURPRISED_MOUTHING.value == "SURPRISED_MOUTHING"

    def test_expression_result_properties(self):
        res = ExpressionResult(
            expression=FacialExpression.QUESTIONING,
            confidence=0.88,
            cautious_description="Appears questioning (Eyebrows raised)",
        )
        assert res.is_questioning is True
        assert res.is_negation is False
        assert res.is_affirmation is False
        d = res.to_dict()
        assert d["expression"] == "QUESTIONING"
        assert d["confidence"] == 0.88

    def test_smoothed_expression_properties(self):
        smoothed = SmoothedExpression(
            stable_expression=FacialExpression.POLITE_SMILING,
            stable_confidence=0.92,
            cautious_description="Appears polite / smiling",
            stability_ratio=0.85,
            is_stable=True,
        )
        assert smoothed.stable_expression == FacialExpression.POLITE_SMILING
        assert smoothed.is_stable is True
        d = smoothed.to_dict()
        assert d["stable_expression"] == "POLITE_SMILING"
        assert d["stability_ratio"] == 0.85


class TestCautiousFormatter:
    """Test that all expression descriptions use honest, cautious wording."""

    def test_cautious_descriptions(self):
        assert get_cautious_description(FacialExpression.NEUTRAL) == "Neutral"
        assert get_cautious_description(FacialExpression.QUESTIONING) == "Appears questioning (Eyebrows raised)"
        assert get_cautious_description(FacialExpression.POLITE_SMILING) == "Appears polite / smiling"
        assert get_cautious_description(FacialExpression.INTENSE_CONFUSED) == "Appears serious / intense (Brows furrowed)"
        assert get_cautious_description(FacialExpression.SURPRISED_MOUTHING) == "Appears surprised / mouthing"

    def test_low_confidence_uncertainty(self):
        desc = get_cautious_description(FacialExpression.QUESTIONING, confidence=0.30, confidence_threshold=0.60)
        assert desc == "Uncertain expression"


class TestFacialExpressionClassifier:
    """Test classification logic for diverse facial non-manual cues."""

    def test_no_face_returns_neutral(self):
        classifier = FacialExpressionClassifier()
        res_none = classifier.classify(None)
        assert res_none.expression == FacialExpression.NEUTRAL
        assert res_none.cautious_description == "No Face Detected"

        res_empty = classifier.classify(FaceDetectionResult(faces=[]))
        assert res_empty.expression == FacialExpression.NEUTRAL

    def test_questioning_expression_classification(self):
        classifier = FacialExpressionClassifier()
        feat = NonManualFeatures(
            left_eyebrow_elevation=0.36,
            right_eyebrow_elevation=0.36,
            eyebrows_raised=True,
            mouth_open_ratio=0.10,
        )
        res = classifier.classify(create_mock_face_result(feat))
        assert res.expression == FacialExpression.QUESTIONING
        assert "questioning" in res.cautious_description.lower()
        assert res.confidence >= 0.50

    def test_polite_smiling_classification(self):
        classifier = FacialExpressionClassifier()
        feat = NonManualFeatures(
            left_eyebrow_elevation=0.15,
            right_eyebrow_elevation=0.15,
            mouth_smile_ratio=0.25,
        )
        res = classifier.classify(create_mock_face_result(feat))
        assert res.expression == FacialExpression.POLITE_SMILING
        assert "smiling" in res.cautious_description.lower()

    def test_intense_confused_classification(self):
        classifier = FacialExpressionClassifier()
        feat = NonManualFeatures(
            eyebrows_furrowed=True,
            left_eyebrow_elevation=0.10,
            right_eyebrow_elevation=0.10,
        )
        res = classifier.classify(create_mock_face_result(feat))
        assert res.expression == FacialExpression.INTENSE_CONFUSED
        assert "serious" in res.cautious_description.lower() or "intense" in res.cautious_description.lower()

    def test_surprised_mouthing_classification(self):
        classifier = FacialExpressionClassifier()
        feat = NonManualFeatures(
            left_eyebrow_elevation=0.38,
            right_eyebrow_elevation=0.38,
            eyebrows_raised=True,
            mouth_open_ratio=0.55,
            mouth_opened=True,
        )
        res = classifier.classify(create_mock_face_result(feat))
        assert res.expression == FacialExpression.SURPRISED_MOUTHING
        assert "surprised" in res.cautious_description.lower() or "mouthing" in res.cautious_description.lower()


class TestExpressionSmoother:
    """Test temporal smoothing and noise rejection for facial expressions."""

    def test_single_frame_glitch_filtered_out(self):
        config = ExpressionSettings(smoothing_window_size=7, stability_threshold=0.50)
        smoother = ExpressionSmoother(config=config)

        # Feed 5 frames of NEUTRAL
        for _ in range(5):
            smoothed = smoother.update(
                ExpressionResult(expression=FacialExpression.NEUTRAL, confidence=0.90)
            )

        assert smoothed.stable_expression == FacialExpression.NEUTRAL

        # Feed 1 frame of glitch QUESTIONING
        glitch = smoother.update(
            ExpressionResult(expression=FacialExpression.QUESTIONING, confidence=0.85)
        )
        # Should still be NEUTRAL because 5/6 frames were NEUTRAL
        assert glitch.stable_expression == FacialExpression.NEUTRAL

    def test_genuine_expression_transition(self):
        config = ExpressionSettings(smoothing_window_size=5, stability_threshold=0.50)
        smoother = ExpressionSmoother(config=config)

        # 5 frames of NEUTRAL
        for _ in range(5):
            smoother.update(ExpressionResult(expression=FacialExpression.NEUTRAL, confidence=0.90))

        # Transition to QUESTIONING over 4 frames
        for _ in range(4):
            smoothed = smoother.update(
                ExpressionResult(expression=FacialExpression.QUESTIONING, confidence=0.95)
            )

        assert smoothed.stable_expression == FacialExpression.QUESTIONING
        assert smoothed.is_stable is True

    def test_reset_clears_history(self):
        smoother = ExpressionSmoother()
        smoother.update(ExpressionResult(expression=FacialExpression.QUESTIONING, confidence=0.95))
        assert len(smoother._history) == 1
        smoother.reset()
        assert len(smoother._history) == 0
