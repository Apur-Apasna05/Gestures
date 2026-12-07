"""
Rule-Based and Heuristic Facial Expression Classifier for Samvaad.

Evaluates MediaPipe 478-landmark non-manual marker features (eyebrow elevation,
furrowing ratio, mouth opening ratio, head orientation) to classify sign language expressions.
"""

import logging
import time
from typing import Dict, Optional
import numpy as np

from backend.config.settings import ExpressionSettings
from backend.face_detection.models import FaceData, FaceDetectionResult
from backend.expression_recognition.models import FacialExpression, ExpressionResult
from backend.expression_recognition.formatter import get_cautious_description

logger = logging.getLogger(__name__)


class FacialExpressionClassifier:
    """
    Classifies non-manual facial and head orientation markers into linguistic categories.
    """

    def __init__(self, config: Optional[ExpressionSettings] = None) -> None:
        self.config = config or ExpressionSettings()
        self.min_confidence = self.config.min_confidence_threshold

    def classify(self, face_result: Optional[FaceDetectionResult]) -> ExpressionResult:
        """
        Classify facial expression from face detection result.

        Args:
            face_result: FaceDetectionResult from FaceDetector.

        Returns:
            ExpressionResult with classification, confidence, and cautious description.
        """
        t_start = time.perf_counter()

        if face_result is None or not face_result.has_face or face_result.primary_face is None:
            return ExpressionResult(
                expression=FacialExpression.NEUTRAL,
                confidence=0.0,
                cautious_description="No Face Detected",
                is_neutral=True,
                latency_ms=0.0,
            )

        face = face_result.primary_face
        feat = face.features

        # Compute candidate evidence scores [0.0, 1.0]
        scores: Dict[str, float] = {
            "QUESTIONING": 0.0,
            "SURPRISED_MOUTHING": 0.0,
            "INTENSE_CONFUSED": 0.0,
            "POLITE_SMILING": 0.0,
            "NEGATION_SHAKE": 0.0,
            "AFFIRMATIVE_NOD": 0.0,
            "NEUTRAL": 0.20,
        }

        # 1. Surprised / Mouthing (Raised Eyebrows + Open Mouth)
        if feat.mouth_opened or feat.mouth_open_ratio >= self.config.mouth_open_threshold:
            mar_norm = min(1.0, feat.mouth_open_ratio / (self.config.mouth_open_threshold + 1e-6))
            brow_boost = 0.2 if feat.eyebrows_raised else 0.0
            scores["SURPRISED_MOUTHING"] = float(np.clip(mar_norm + brow_boost, 0.0, 1.0))

        # 2. Questioning (Raised Eyebrows without wide open mouth)
        elif feat.eyebrows_raised or (0.5 * (feat.left_eyebrow_elevation + feat.right_eyebrow_elevation)) >= self.config.eyebrow_raise_threshold:
            avg_elev = 0.5 * (feat.left_eyebrow_elevation + feat.right_eyebrow_elevation)
            elev_norm = min(1.0, 0.70 + (avg_elev - self.config.eyebrow_raise_threshold) * 2.0)
            scores["QUESTIONING"] = float(np.clip(elev_norm, 0.70, 1.0))

        # 3. Intense / Confused (Furrowed Eyebrows)
        if feat.eyebrows_furrowed:
            scores["INTENSE_CONFUSED"] = 0.90

        # 4. Polite / Smiling (Smile Curvature)
        if feat.mouth_smile_ratio >= 0.10:
            smile_norm = min(1.0, feat.mouth_smile_ratio / (self.config.smile_threshold + 1e-6))
            scores["POLITE_SMILING"] = float(np.clip(smile_norm, 0.0, 1.0))

        # 5. Head Turn / Negation Shake
        if abs(feat.head_yaw) >= 10.0:
            yaw_norm = min(1.0, abs(feat.head_yaw) / (self.config.head_turn_threshold_deg + 1e-6))
            scores["NEGATION_SHAKE"] = float(np.clip(yaw_norm, 0.0, 1.0))

        # 6. Affirmative Nod
        if feat.head_pitch >= 8.0:
            pitch_norm = min(1.0, feat.head_pitch / (self.config.head_nod_threshold_deg + 1e-6))
            scores["AFFIRMATIVE_NOD"] = float(np.clip(pitch_norm, 0.0, 1.0))

        # 7. Neutral (Default baseline when no non-manual marker is active)
        max_active = max(v for k, v in scores.items() if k != "NEUTRAL")
        if max_active < 0.30:
            scores["NEUTRAL"] = 0.95

        # Winning category
        best_name = max(scores, key=scores.get)
        best_score = scores[best_name]

        expression = FacialExpression(best_name)
        if best_name != "NEUTRAL" and best_score < self.min_confidence:
            expression = FacialExpression.UNCERTAIN

        cautious_desc = get_cautious_description(
            expression=expression,
            confidence=best_score,
            confidence_threshold=self.min_confidence,
        )

        t_end = time.perf_counter()
        latency = (t_end - t_start) * 1000.0

        return ExpressionResult(
            expression=expression,
            confidence=best_score,
            cautious_description=cautious_desc,
            raw_scores=scores,
            is_neutral=(expression == FacialExpression.NEUTRAL),
            latency_ms=latency,
        )
