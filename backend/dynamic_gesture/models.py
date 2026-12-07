"""
Dynamic Gesture Recognition Data Models for Samvaad.

Defines sequence prediction results, motion energy metrics, and temporal telemetry.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class DynamicPredictionResult:
    """Encapsulates output from temporal recurrent sequence model inference."""

    label: str  # Recognized dynamic sign, "Stationary", "Uncertain", or "Buffering..."
    confidence: float  # Model probability in [0.0, 1.0]
    is_uncertain: bool = False
    motion_energy: float = 0.0  # Mean landmark velocity displacement across sequence
    is_active_motion: bool = False  # True if motion_energy >= threshold
    buffer_fill_pct: float = 1.0  # Buffer fullness percentage [0.0, 1.0]
    raw_class: str = ""
    raw_confidence: float = 0.0
    probabilities: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    timestamp: float = 0.0

    @property
    def is_recognized(self) -> bool:
        """True if a dynamic gesture was recognized with high confidence and active motion."""
        return (
            not self.is_uncertain
            and self.is_active_motion
            and self.label not in ("Uncertain", "Stationary", "Buffering...", "No Hand Detected", "Model Not Loaded")
        )

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "is_uncertain": self.is_uncertain,
            "motion_energy": round(self.motion_energy, 4),
            "is_active_motion": self.is_active_motion,
            "buffer_fill_pct": round(self.buffer_fill_pct, 2),
            "raw_class": self.raw_class,
            "raw_confidence": round(self.raw_confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "latency_ms": round(self.latency_ms, 2),
        }
