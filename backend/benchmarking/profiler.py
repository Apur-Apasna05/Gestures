"""
End-to-End Multimodal Pipeline Benchmark and Latency Profiler for Samvaad (Phase 23).
"""

from dataclasses import dataclass, field
import logging
import time
from typing import Dict, List
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PipelineLatencyBenchmark:
    """Detailed timing breakdown per pipeline component in milliseconds."""

    hand_tracking_ms: float = 0.0
    face_mesh_ms: float = 0.0
    preprocessing_ms: float = 0.0
    gesture_classification_ms: float = 0.0
    expression_classification_ms: float = 0.0
    two_handed_classification_ms: float = 0.0
    emotion_analysis_ms: float = 0.0
    multimodal_fusion_ms: float = 0.0
    translation_ms: float = 0.0
    total_pipeline_ms: float = 0.0
    achieved_fps: float = 0.0

    def to_dict(self) -> dict:
        return {
            "hand_tracking_ms": round(self.hand_tracking_ms, 2),
            "face_mesh_ms": round(self.face_mesh_ms, 2),
            "preprocessing_ms": round(self.preprocessing_ms, 2),
            "gesture_classification_ms": round(self.gesture_classification_ms, 2),
            "expression_classification_ms": round(self.expression_classification_ms, 2),
            "two_handed_classification_ms": round(self.two_handed_classification_ms, 2),
            "emotion_analysis_ms": round(self.emotion_analysis_ms, 2),
            "multimodal_fusion_ms": round(self.multimodal_fusion_ms, 2),
            "translation_ms": round(self.translation_ms, 2),
            "total_pipeline_ms": round(self.total_pipeline_ms, 2),
            "achieved_fps": round(self.achieved_fps, 1),
        }


class PipelineProfiler:
    """
    Measures and aggregates component-level latencies across N iterations.
    """

    def __init__(self) -> None:
        self.records: List[PipelineLatencyBenchmark] = []

    def record(self, benchmark: PipelineLatencyBenchmark) -> None:
        self.records.append(benchmark)

    def compute_summary(self) -> Dict[str, float]:
        """Compute average latency per module and average FPS."""
        if not self.records:
            return {}

        totals = [r.total_pipeline_ms for r in self.records]
        fps_vals = [r.achieved_fps for r in self.records]

        return {
            "num_frames": len(self.records),
            "mean_total_latency_ms": round(float(np.mean(totals)), 2),
            "p95_total_latency_ms": round(float(np.percentile(totals, 95)), 2),
            "mean_fps": round(float(np.mean(fps_vals)), 1),
            "mean_preprocessing_ms": round(float(np.mean([r.preprocessing_ms for r in self.records])), 2),
            "mean_gesture_classification_ms": round(float(np.mean([r.gesture_classification_ms for r in self.records])), 2),
            "mean_multimodal_fusion_ms": round(float(np.mean([r.multimodal_fusion_ms for r in self.records])), 2),
        }
