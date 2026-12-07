"""
Temporal Expression Smoother for Samvaad.

Maintains a sliding FIFO buffer across recent frames to filter out blinking,
momentary facial twitches, and transient detection noise.
"""

from collections import Counter
from typing import List, Optional
import numpy as np

from backend.config.settings import ExpressionSettings
from backend.expression_recognition.models import (
    FacialExpression,
    ExpressionResult,
    SmoothedExpression,
)
from backend.expression_recognition.formatter import get_cautious_description


class ExpressionSmoother:
    """
    Stabilizes facial expression predictions across a temporal sliding window.
    """

    def __init__(self, config: Optional[ExpressionSettings] = None) -> None:
        self.config = config or ExpressionSettings()
        self.window_size = max(1, self.config.smoothing_window_size)
        self.stability_threshold = self.config.stability_threshold
        self._history: List[ExpressionResult] = []

    def reset(self) -> None:
        """Clear temporal smoothing history."""
        self._history.clear()

    def update(self, instant_result: ExpressionResult) -> SmoothedExpression:
        """
        Ingest single-frame expression result and return stabilized prediction.

        Args:
            instant_result: Instantaneous ExpressionResult.

        Returns:
            SmoothedExpression container with stable classification.
        """
        # Append to FIFO window
        self._history.append(instant_result)
        if len(self._history) > self.window_size:
            self._history.pop(0)

        # Count frequencies
        expressions = [r.expression for r in self._history]
        counts = Counter(expressions)
        majority_expr, majority_count = counts.most_common(1)[0]
        stability_ratio = majority_count / len(self._history)

        # Compute average confidence for majority expression
        majority_confs = [r.confidence for r in self._history if r.expression == majority_expr]
        avg_conf = float(np.mean(majority_confs)) if majority_confs else 1.0

        is_stable = stability_ratio >= self.stability_threshold
        stable_expr = majority_expr if is_stable else instant_result.expression

        cautious_desc = get_cautious_description(
            expression=stable_expr,
            confidence=avg_conf,
            confidence_threshold=self.config.min_confidence_threshold,
        )

        return SmoothedExpression(
            stable_expression=stable_expr,
            stable_confidence=avg_conf,
            cautious_description=cautious_desc,
            stability_ratio=stability_ratio,
            is_stable=is_stable,
            instant_expression=instant_result.expression,
            instant_confidence=instant_result.confidence,
        )
