"""
Two-Handed Compound Sign Classifier for Samvaad & Meeting Collaboration.

Evaluates relative bimanual geometric metrics between both hands to classify
compound two-handed sign postures:
- NAMASTE (Palms pressed together 🙏)
- HOUSE / ROOF (Fingertips touching in roof formation 🏠)
- BOOK / SHARE_SCREEN (Open palms facing upward / parallel 📖)
"""

import logging
from typing import Optional
from backend.hand_detection.models import HandDetectionResult
from backend.two_handed.models import TwoHandedPrediction, BimanualMetrics
from backend.two_handed.geometry import BimanualGeometryExtractor

logger = logging.getLogger(__name__)


class TwoHandedSignClassifier:
    """
    Classifies compound two-handed sign postures using relative bimanual geometric metrics.
    """

    def __init__(self) -> None:
        self.extractor = BimanualGeometryExtractor()

    def classify(self, hand_result: HandDetectionResult) -> TwoHandedPrediction:
        """
        Evaluate whether the current two-handed configuration corresponds to a bimanual sign.
        """
        if hand_result.detected_count < 2:
            return TwoHandedPrediction(
                label="Single Hand / None",
                confidence=0.0,
                is_two_handed=False,
                bimanual_metrics=None,
            )

        metrics = self.extractor.extract_metrics(hand_result)
        if metrics is None:
            return TwoHandedPrediction(
                label="Uncertain Bimanual",
                confidence=0.0,
                is_two_handed=False,
            )

        idx_dist = metrics.inter_index_tip_distance
        thumb_dist = metrics.inter_thumb_tip_distance
        wrist_dist = metrics.inter_wrist_distance
        parallelism = metrics.palms_parallelism_score

        # 1. HOUSE / ROOF / STRUCTURE: Fingertips touching at angle, wrists separated
        if idx_dist < 0.22 and wrist_dist > 0.18 and wrist_dist > idx_dist * 1.25:
            return TwoHandedPrediction(
                label="HOUSE",
                confidence=0.94,
                is_two_handed=True,
                bimanual_metrics=metrics,
            )

        # 2. NAMASTE / PRAYER / GREETINGS: Palms facing each other closely, fingertips and wrists close
        if (idx_dist < 0.24 or thumb_dist < 0.24) and wrist_dist < 0.35 and parallelism < -0.20:
            return TwoHandedPrediction(
                label="NAMASTE",
                confidence=0.96,
                is_two_handed=True,
                bimanual_metrics=metrics,
            )

        # 3. BOOK / SHARE_SCREEN / OPEN_HANDS: Palms facing up/parallel, wrists close
        if (wrist_dist < 0.28 and idx_dist > 0.10) or (parallelism > 0.25 and wrist_dist < 0.35):
            return TwoHandedPrediction(
                label="BOOK",
                confidence=0.92,
                is_two_handed=True,
                bimanual_metrics=metrics,
            )

        # Fallback for general bimanual presence
        return TwoHandedPrediction(
            label="BIMANUAL_SIGN",
            confidence=0.75,
            is_two_handed=True,
            bimanual_metrics=metrics,
        )
