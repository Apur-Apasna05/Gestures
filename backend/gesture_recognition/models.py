"""
Data Models for Static Gesture Recognition and Predictions in Samvaad.
"""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional


@dataclass
class PredictionResult:
    """Encapsulates the ML classification result for a single frame."""

    label: str  # e.g., "HELLO", "WATER", "Uncertain"
    confidence: float  # Top class probability in [0.0, 1.0]
    probabilities: Dict[str, float] = field(default_factory=dict)
    is_uncertain: bool = False  # True if below confidence threshold
    raw_class: str = ""  # Highest un-thresholded class label
    raw_confidence: float = 0.0  # Highest un-thresholded probability
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self):
        if not self.raw_class:
            self.raw_class = self.label
        if self.raw_confidence == 0.0:
            self.raw_confidence = self.confidence

    @property
    def inference_time_ms(self) -> float:
        return self.latency_ms

    @property
    def is_recognized(self) -> bool:
        """True if prediction was recognized with high confidence (not uncertain or empty)."""
        return not self.is_uncertain and self.label not in (
            "No Hand Detected",
            "Uncertain",
            "Model Not Loaded",
        )

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "is_uncertain": self.is_uncertain,
            "is_recognized": self.is_recognized,
            "raw_class": self.raw_class,
            "raw_confidence": round(self.raw_confidence, 4),
            "latency_ms": round(self.latency_ms, 2),
            "top_probabilities": {
                k: round(v, 4)
                for k, v in sorted(
                    self.probabilities.items(), key=lambda x: x[1], reverse=True
                )[:3]
            },
        }


@dataclass
class SmoothedPrediction:
    """Result of temporal smoothing across rolling frame window."""

    stable_label: str
    stable_confidence: float
    stability_ratio: float = 1.0
    is_stable: bool = True
    instant_label: str = ""
    instant_confidence: float = 1.0
    history_window: List[str] = field(default_factory=list)
    averaged_probabilities: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self):
        if not self.instant_label:
            self.instant_label = self.stable_label
            self.instant_confidence = self.stable_confidence

    @property
    def is_recognized(self) -> bool:
        return self.is_stable and self.stable_label not in (
            "No Hand Detected",
            "Uncertain",
            "Model Not Loaded",
        )

    def to_dict(self) -> dict:
        return {
            "stable_label": self.stable_label,
            "stable_confidence": round(self.stable_confidence, 4),
            "stability_ratio": round(self.stability_ratio, 2),
            "is_stable": self.is_stable,
            "is_recognized": self.is_recognized,
            "instant_label": self.instant_label,
            "instant_confidence": round(self.instant_confidence, 4),
            "history_window": self.history_window,
            "averaged_probabilities": {
                k: round(v, 4) for k, v in self.averaged_probabilities.items()
            },
            "latency_ms": round(self.latency_ms, 2),
        }
