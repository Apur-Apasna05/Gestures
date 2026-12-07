"""
Multimodal Emotion and Sentiment Analyzer for Samvaad (Phase 19).
"""

from typing import Optional
from backend.face_detection.models import FaceDetectionResult, NonManualFeatures
from backend.emotion.models import EmotionCategory, AffectiveState


class MultimodalEmotionAnalyzer:
    """
    Synthesizes facial non-manual cues and gesture motion energy into continuous
    valence-arousal metrics and affective categories.
    """

    def analyze(
        self,
        face_result: Optional[FaceDetectionResult] = None,
        motion_energy: float = 0.0,
    ) -> AffectiveState:
        """
        Derive the current affective state from facial features and gesture energy.
        """
        features: Optional[NonManualFeatures] = None
        if face_result and face_result.has_face:
            features = face_result.primary_face.features

        if features is None:
            # Baseline neutral when face not present
            return AffectiveState(
                primary_emotion=EmotionCategory.CALM_NEUTRAL,
                valence=0.0,
                arousal=min(1.0, motion_energy * 2.0),
                confidence=0.50,
                tts_rate_modifier=1.0,
            )

        # 1. Valence Calculation [-1.0, +1.0]
        # Smile increases valence, eyebrow furrowing decreases valence
        smile_val = features.mouth_smile_ratio
        is_furrowed = features.eyebrows_furrowed
        furrow_weight = 0.4 if is_furrowed else 0.0
        valence = float(np_clip((smile_val * 3.5) - furrow_weight, -1.0, 1.0))

        # 2. Arousal Calculation [0.0, 1.0]
        # Elevated brows, open mouth, and motion energy increase arousal
        brow_elev = max(0.0, ((features.left_eyebrow_elevation + features.right_eyebrow_elevation) / 2.0) - 0.20)
        mouth_open = max(0.0, features.mouth_open_ratio - 0.20)
        arousal = float(np_clip(motion_energy + (brow_elev * 2.0) + (mouth_open * 1.5), 0.0, 1.0))

        # 3. Categorical Emotion Classification
        if smile_val > 0.10:
            emotion = EmotionCategory.JOYFUL
            rate_mod = 1.05
            pitch_mod = 1.10
        elif is_furrowed and arousal > 0.35:
            emotion = EmotionCategory.URGENT_DISTRESS
            rate_mod = 1.25
            pitch_mod = 1.15
        elif (features.eyebrows_raised or brow_elev > 0.08) and (features.mouth_opened or mouth_open > 0.10):
            emotion = EmotionCategory.CONFUSED_CURIOUS
            rate_mod = 0.95
            pitch_mod = 1.05
        elif is_furrowed:
            emotion = EmotionCategory.SERIOUS_FOCUSED
            rate_mod = 0.95
            pitch_mod = 0.90
        else:
            emotion = EmotionCategory.CALM_NEUTRAL
            rate_mod = 1.0
            pitch_mod = 1.0

        return AffectiveState(
            primary_emotion=emotion,
            valence=valence,
            arousal=arousal,
            confidence=0.88,
            tts_rate_modifier=rate_mod,
            tts_pitch_modifier=pitch_mod,
        )


def np_clip(val: float, min_val: float, max_val: float) -> float:
    """Utility clamp helper."""
    return max(min_val, min(max_val, val))
