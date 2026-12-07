"""
Temporal Prediction Smoothing Engine for Samvaad.

Implements rolling-window probability averaging, majority voting, and stability
thresholding to eliminate single-frame noise and prevent UI flickering.
"""

import collections
import logging
import time
from typing import Dict, List, Optional

from backend.config.settings import SmoothingSettings
from backend.gesture_recognition.models import PredictionResult, SmoothedPrediction

logger = logging.getLogger(__name__)


class TemporalSmoother:
    """
    Stabilizes real-time gesture predictions across consecutive video frames.
    """

    def __init__(
        self,
        config: Optional[SmoothingSettings] = None,
        confidence_threshold: float = 0.70,
    ) -> None:
        self.config = config or SmoothingSettings()
        self.confidence_threshold = confidence_threshold
        self.window_size = max(3, self.config.window_size)
        self.stability_threshold = self.config.stability_threshold
        self.reset_limit = self.config.hand_absence_reset_frames

        self._history: collections.deque[PredictionResult] = collections.deque(
            maxlen=self.window_size
        )
        self._active_stable_label: str = "No Hand Detected"
        self._active_stable_confidence: float = 0.0
        self._consecutive_no_hand: int = 0

    def reset(self) -> None:
        """Clear smoothing history and reset active state."""
        self._history.clear()
        self._active_stable_label = "No Hand Detected"
        self._active_stable_confidence = 0.0
        self._consecutive_no_hand = 0

    def update(self, prediction: PredictionResult) -> SmoothedPrediction:
        """
        Incorporate a new instantaneous prediction and compute smoothed output.

        Args:
            prediction: Raw single-frame PredictionResult from StaticGestureClassifier.

        Returns:
            SmoothedPrediction: Stabilized prediction with consistency metrics.
        """
        t_start = time.perf_counter()
        now_ts = time.time()

        self._history.append(prediction)

        # Handle No Hand Detected frames
        if prediction.label == "No Hand Detected":
            self._consecutive_no_hand += 1
            if self._consecutive_no_hand >= self.reset_limit:
                self._active_stable_label = "No Hand Detected"
                self._active_stable_confidence = 0.0
                return SmoothedPrediction(
                    stable_label="No Hand Detected",
                    stable_confidence=0.0,
                    stability_ratio=1.0,
                    is_stable=True,
                    instant_label=prediction.label,
                    instant_confidence=prediction.confidence,
                    history_window=[p.label for p in self._history],
                    averaged_probabilities={},
                    latency_ms=(time.perf_counter() - t_start) * 1000.0,
                    timestamp=now_ts,
                )
        else:
            self._consecutive_no_hand = 0

        # Filter window for valid hand frames
        valid_predictions = [p for p in self._history if p.label != "No Hand Detected" and p.probabilities]

        if not valid_predictions:
            return SmoothedPrediction(
                stable_label=self._active_stable_label,
                stable_confidence=self._active_stable_confidence,
                stability_ratio=0.0,
                is_stable=False,
                instant_label=prediction.label,
                instant_confidence=prediction.confidence,
                history_window=[p.label for p in self._history],
                averaged_probabilities={},
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                timestamp=now_ts,
            )

        # 1. Compute vote distribution across window
        votes = [p.raw_class for p in valid_predictions if p.raw_class and p.raw_class != "None"]
        if not votes:
            votes = [p.label for p in valid_predictions]

        vote_counts: Dict[str, int] = {}
        for v in votes:
            vote_counts[v] = vote_counts.get(v, 0) + 1

        best_candidate = max(vote_counts.keys(), key=lambda k: vote_counts[k])
        stability_ratio = vote_counts[best_candidate] / max(1, len(valid_predictions))

        # 2. Average confidence of the candidate class across its occurrences
        matching_preds = [p for p in valid_predictions if p.raw_class == best_candidate or p.label == best_candidate]
        if matching_preds:
            candidate_confidence = sum(
                p.probabilities.get(best_candidate, p.confidence) for p in matching_preds
            ) / len(matching_preds)
        else:
            candidate_confidence = 0.0

        # Also compute window-wide averaged probabilities for telemetry
        all_classes = set()
        for p in valid_predictions:
            all_classes.update(p.probabilities.keys())

        avg_probs: Dict[str, float] = {}
        for cls in all_classes:
            avg_probs[cls] = sum(p.probabilities.get(cls, 0.0) for p in valid_predictions) / len(valid_predictions)

        # 3. State Transition Decision
        if candidate_confidence < self.confidence_threshold:
            self._active_stable_label = "Uncertain"
            self._active_stable_confidence = candidate_confidence
            is_stable = True
        elif stability_ratio >= self.stability_threshold and candidate_confidence >= self.confidence_threshold:
            self._active_stable_label = best_candidate
            self._active_stable_confidence = candidate_confidence
            is_stable = True
        else:
            is_stable = False

        t_end = time.perf_counter()
        latency = (t_end - t_start) * 1000.0

        return SmoothedPrediction(
            stable_label=self._active_stable_label,
            stable_confidence=self._active_stable_confidence,
            stability_ratio=stability_ratio,
            is_stable=is_stable,
            instant_label=prediction.label,
            instant_confidence=prediction.confidence,
            history_window=[p.label for p in self._history],
            averaged_probabilities=avg_probs,
            latency_ms=latency,
            timestamp=now_ts,
        )
