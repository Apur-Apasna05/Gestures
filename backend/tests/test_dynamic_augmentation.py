"""
Unit and Integration Tests for Dynamic Sequence Augmentation and Evaluation (Phase 17).
"""

import numpy as np
import pytest
import torch

from backend.dynamic_gesture.augmentor import SequenceAugmentor
from backend.dynamic_gesture.evaluator import DynamicModelEvaluator
from backend.dynamic_gesture.network import DynamicSignGRU


class TestSequenceAugmentor:
    """Test temporal and spatial sequence augmentation."""

    def test_gaussian_jitter_shape_and_range(self):
        seq = np.ones((30, 126), dtype=np.float32)
        augmented = SequenceAugmentor.add_gaussian_jitter(seq, sigma=0.02)
        assert augmented.shape == (30, 126)
        assert not np.array_equal(seq, augmented)

    def test_time_warp_stretching(self):
        seq = np.ones((30, 126), dtype=np.float32)
        warped_slow = SequenceAugmentor.time_warp(seq, speed_factor=0.8)
        assert warped_slow.shape == (30, 126)

        warped_fast = SequenceAugmentor.time_warp(seq, speed_factor=1.3)
        assert warped_fast.shape == (30, 126)

    def test_composite_augment(self):
        augmentor = SequenceAugmentor()
        seq = np.random.uniform(0.1, 0.9, (30, 126)).astype(np.float32)
        out = augmentor.augment(seq, jitter_sigma=0.01, speed_factor=1.1, scale_factor=0.95)
        assert out.shape == (30, 126)


class TestDynamicModelEvaluator:
    """Test multi-class sequence model benchmarking."""

    def test_evaluator_metrics_computation(self):
        label_map = {"HELLO_WAVE": 0, "THANK_YOU": 1, "HELP": 2}
        model = DynamicSignGRU(input_size=126, hidden_size=32, num_classes=3)
        evaluator = DynamicModelEvaluator(model, label_map)

        # 10 mock test sequences
        x_test = np.random.randn(10, 30, 126).astype(np.float32)
        y_test = np.random.randint(0, 3, size=(10,))

        report = evaluator.evaluate(x_test, y_test)
        assert "accuracy" in report
        assert "macro_f1" in report
        assert "latency_ms_per_seq" in report
        assert "confusion_matrix" in report
        assert report["num_samples"] == 10
