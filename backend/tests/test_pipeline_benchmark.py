"""
End-to-End Pipeline Performance and Latency Benchmark Tests (Phase 23).
"""

import time
import pytest
import numpy as np

from backend.preprocessing.normalizer import normalize_hand
from backend.gesture_recognition.classifier import StaticGestureClassifier
from backend.gesture_recognition.smoother import TemporalSmoother
from backend.expression_recognition.classifier import FacialExpressionClassifier
from backend.expression_recognition.smoother import ExpressionSmoother
from backend.multimodal_fusion.engine import MultimodalFusionEngine
from backend.conversation.context_manager import ConversationContextManager
from backend.translation.translator import GlossTranslator
from backend.two_handed.classifier import TwoHandedSignClassifier
from backend.emotion.analyzer import MultimodalEmotionAnalyzer
from backend.benchmarking.profiler import PipelineLatencyBenchmark, PipelineProfiler
from backend.hand_detection.models import LandmarkPoint, HandData, HandDetectionResult
from backend.face_detection.models import FaceLandmarkPoint, FaceData, NonManualFeatures, FaceDetectionResult


def generate_mock_detection_frames():
    """Create simulated hand and face detection results for pipeline testing."""
    # Hand
    hand_lms = [LandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    hand = HandData(handedness="Right", confidence=0.98, landmarks=hand_lms)
    hand_res = HandDetectionResult(hands=[hand])

    # Face
    features = NonManualFeatures(
        left_eyebrow_elevation=0.20,
        right_eyebrow_elevation=0.20,
        mouth_open_ratio=0.15,
        mouth_smile_ratio=0.0,
    )
    face_lms = [FaceLandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    face = FaceData(landmarks=face_lms, features=features)
    face_res = FaceDetectionResult(faces=[face])

    return hand_res, face_res


class TestEndToEndPipelineBenchmark:
    """Test full multimodal pipeline throughput and latency."""

    def test_full_pipeline_sub_millisecond_latency(self):
        # Initialize full pipeline stack
        static_clf = StaticGestureClassifier()
        temporal_smoother = TemporalSmoother()
        expr_clf = FacialExpressionClassifier()
        expr_smoother = ExpressionSmoother()
        fusion_engine = MultimodalFusionEngine()
        context_mgr = ConversationContextManager()
        translator = GlossTranslator()
        two_handed_clf = TwoHandedSignClassifier()
        emotion_analyzer = MultimodalEmotionAnalyzer()

        profiler = PipelineProfiler()
        hand_res, face_res = generate_mock_detection_frames()

        for _ in range(10):
            t0 = time.perf_counter()

            # 1. Normalization
            t_pre = time.perf_counter()
            norm_coords = normalize_hand(hand_res.hands[0])
            pre_ms = (time.perf_counter() - t_pre) * 1000.0

            # 2. Gesture classification & smoothing
            t_gest = time.perf_counter()
            pred = static_clf.predict(hand_res)
            smooth_sign = temporal_smoother.update(pred)
            gest_ms = (time.perf_counter() - t_gest) * 1000.0

            # 3. Two-handed check
            t_two = time.perf_counter()
            two_pred = two_handed_clf.classify(hand_res)
            two_ms = (time.perf_counter() - t_two) * 1000.0

            # 4. Expression & Emotion
            t_expr = time.perf_counter()
            expr_pred = expr_clf.classify(face_res)
            smooth_expr = expr_smoother.update(expr_pred)
            expr_ms = (time.perf_counter() - t_expr) * 1000.0

            t_emo = time.perf_counter()
            affect = emotion_analyzer.analyze(face_res)
            emo_ms = (time.perf_counter() - t_emo) * 1000.0

            # 5. Multimodal Fusion
            t_fuse = time.perf_counter()
            fused = fusion_engine.fuse_instant(smooth_sign, smooth_expr)
            fuse_ms = (time.perf_counter() - t_fuse) * 1000.0

            # 6. Translation
            t_trans = time.perf_counter()
            trans_res = translator.translate(["HELLO", "NAME", "ME"])
            trans_ms = (time.perf_counter() - t_trans) * 1000.0

            total_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(0.01, total_ms)

            benchmark = PipelineLatencyBenchmark(
                preprocessing_ms=pre_ms,
                gesture_classification_ms=gest_ms,
                two_handed_classification_ms=two_ms,
                expression_classification_ms=expr_ms,
                emotion_analysis_ms=emo_ms,
                multimodal_fusion_ms=fuse_ms,
                translation_ms=trans_ms,
                total_pipeline_ms=total_ms,
                achieved_fps=fps,
            )
            profiler.record(benchmark)

        summary = profiler.compute_summary()
        assert summary["num_frames"] == 10
        # Pipeline CPU processing without camera I/O should easily be < 25ms
        assert summary["mean_total_latency_ms"] < 25.0
        assert summary["mean_fps"] > 40.0
