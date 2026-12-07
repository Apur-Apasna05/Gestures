"""
Unit and Integration Tests for Sign Language MNIST Pipeline.
"""

import pytest
import numpy as np
import torch

from backend.data_collection.mnist_dataset import (
    MNIST_LABEL_MAP,
    DENSE_CLASSES,
    CLASS_TO_DENSE,
    RAW_TO_DENSE,
)
from backend.gesture_recognition.mnist_cnn import SignLanguageCNN
from backend.gesture_recognition.mnist_classifier import SignLanguageMNISTClassifier


class TestSignLanguageMNISTComponents:
    """Test Sign Language MNIST data structures, CNN forward pass, and classifier inference."""

    def test_dense_class_mappings(self):
        assert len(DENSE_CLASSES) == 24
        assert "A" in DENSE_CLASSES
        assert "Y" in DENSE_CLASSES
        assert "J" not in DENSE_CLASSES  # J is dynamic in standard MNIST
        assert "Z" not in DENSE_CLASSES  # Z is dynamic in standard MNIST
        assert CLASS_TO_DENSE["A"] == 0

    def test_cnn_forward_shape(self):
        model = SignLanguageCNN(num_classes=24)
        model.eval()
        dummy_batch = torch.randn(4, 1, 28, 28)
        logits = model(dummy_batch)
        assert logits.shape == (4, 24)

    def test_mnist_classifier_dummy_image(self):
        classifier = SignLanguageMNISTClassifier()
        # Test 28x28 dummy image
        img = np.random.randint(0, 255, (28, 28), dtype=np.uint8)
        pred = classifier.predict_image(img)
        assert pred.label is not None
        assert 0.0 <= pred.confidence <= 1.0

    def test_mnist_classifier_bgr_crop(self):
        classifier = SignLanguageMNISTClassifier()
        # Test 100x100 BGR camera crop
        crop = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        pred = classifier.predict_crop_from_bgr(crop)
        assert pred.label is not None
        assert pred.latency_ms >= 0.0
