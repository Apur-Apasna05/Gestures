"""
Unit and Integration Tests for Multimodal Emotion Analysis (Phase 19).
"""

import pytest

from backend.face_detection.models import FaceDetectionResult, FaceData, NonManualFeatures, FaceLandmarkPoint
from backend.emotion.models import EmotionCategory, AffectiveState
from backend.emotion.analyzer import MultimodalEmotionAnalyzer


def create_mock_face_result(
    smile: float = 0.0,
    furrow: bool = False,
    elevation: float = 0.20,
    mouth_open: float = 0.15,
) -> FaceDetectionResult:
    """Create test FaceDetectionResult with specific non-manual features."""
    features = NonManualFeatures(
        left_eyebrow_elevation=elevation,
        right_eyebrow_elevation=elevation,
        eyebrows_raised=elevation > 0.28,
        eyebrows_furrowed=furrow,
        mouth_open_ratio=mouth_open,
        mouth_opened=mouth_open > 0.35,
        mouth_smile_ratio=smile,
        head_yaw=0.0,
        head_pitch=0.0,
        head_roll=0.0,
    )
    landmarks = [FaceLandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    face = FaceData(landmarks=landmarks, features=features)
    return FaceDetectionResult(faces=[face])


class TestMultimodalEmotionAnalyzer:
    """Test valence-arousal calculations and emotion categorization."""

    def test_neutral_face_analysis(self):
        analyzer = MultimodalEmotionAnalyzer()
        res = analyzer.analyze(create_mock_face_result(smile=0.0, furrow=False))
        assert res.primary_emotion == EmotionCategory.CALM_NEUTRAL
        assert -0.3 <= res.valence <= 0.3

    def test_joyful_smiling_analysis(self):
        analyzer = MultimodalEmotionAnalyzer()
        res = analyzer.analyze(create_mock_face_result(smile=0.25, furrow=False))
        assert res.primary_emotion == EmotionCategory.JOYFUL
        assert res.valence > 0.3
        assert res.tts_pitch_modifier >= 1.05

    def test_urgent_distress_analysis(self):
        analyzer = MultimodalEmotionAnalyzer()
        res = analyzer.analyze(
            create_mock_face_result(smile=-0.1, furrow=True, mouth_open=0.40),
            motion_energy=0.30,
        )
        assert res.primary_emotion == EmotionCategory.URGENT_DISTRESS
        assert res.valence < 0.0
        assert res.arousal > 0.35
        assert res.tts_rate_modifier >= 1.15

    def test_no_face_fallback(self):
        analyzer = MultimodalEmotionAnalyzer()
        res = analyzer.analyze(None, motion_energy=0.1)
        assert res.primary_emotion == EmotionCategory.CALM_NEUTRAL
