"""
Unit and Integration Tests for Samvaad Static Sign Recognition Module (Phase 5).
"""

from pathlib import Path
import numpy as np
import pytest

from backend.config.vocabulary import VocabularyConfig
from backend.hand_detection.models import LandmarkPoint, HandData, HandDetectionResult
from backend.gesture_recognition.models import PredictionResult
from backend.gesture_recognition.classifier import StaticGestureClassifier
from backend.gesture_recognition.trainer import StaticModelTrainer
from backend.data_collection.collector import DatasetCollector


def create_distinct_hand_result(pattern_type: str = "A", noise: float = 0.0) -> HandDetectionResult:
    """
    Create distinct synthetic hand configurations with unique geometric joint angles.
    """
    coords = np.zeros((21, 3), dtype=np.float32)

    if pattern_type == "A":  # OPEN PALM (fingers spread wide)
        coords[0] = [0.0, 0.0, 0.0]
        coords[1:5] = [[-0.2, -0.2, 0.0], [-0.3, -0.4, 0.0], [-0.4, -0.6, 0.0], [-0.5, -0.8, 0.0]]
        coords[5:9] = [[-0.15, -0.4, 0.0], [-0.2, -0.6, 0.0], [-0.25, -0.8, 0.0], [-0.3, -1.0, 0.0]]
        coords[9:13] = [[0.0, -0.4, 0.0], [0.0, -0.65, 0.0], [0.0, -0.9, 0.0], [0.0, -1.15, 0.0]]
        coords[13:17] = [[0.15, -0.4, 0.0], [0.2, -0.6, 0.0], [0.25, -0.8, 0.0], [0.3, -1.0, 0.0]]
        coords[17:21] = [[0.25, -0.3, 0.0], [0.35, -0.5, 0.0], [0.45, -0.7, 0.0], [0.55, -0.9, 0.0]]

    elif pattern_type == "B":  # CLOSED FIST (all fingertips curled tightly to palm)
        coords[0] = [0.0, 0.0, 0.0]
        coords[1:5] = [[-0.1, -0.1, -0.1], [-0.05, -0.2, -0.1], [0.0, -0.2, -0.1], [0.05, -0.2, -0.1]]
        coords[5:9] = [[-0.1, -0.3, 0.0], [-0.1, -0.35, -0.1], [-0.05, -0.25, -0.1], [-0.05, -0.15, -0.05]]
        coords[9:13] = [[0.0, -0.3, 0.0], [0.0, -0.35, -0.1], [0.0, -0.25, -0.1], [0.0, -0.15, -0.05]]
        coords[13:17] = [[0.1, -0.3, 0.0], [0.1, -0.35, -0.1], [0.08, -0.25, -0.1], [0.05, -0.15, -0.05]]
        coords[17:21] = [[0.18, -0.25, 0.0], [0.18, -0.3, -0.1], [0.15, -0.2, -0.1], [0.12, -0.15, -0.05]]

    elif pattern_type == "C":  # POINTING (Index straight up, others curled in)
        coords[0] = [0.0, 0.0, 0.0]
        coords[1:5] = [[-0.1, -0.1, -0.05], [-0.15, -0.2, -0.05], [-0.1, -0.2, -0.05], [-0.05, -0.2, -0.05]]
        coords[5:9] = [[-0.05, -0.4, 0.0], [-0.05, -0.7, 0.0], [-0.05, -1.0, 0.0], [-0.05, -1.3, 0.0]]
        coords[9:13] = [[0.05, -0.3, 0.0], [0.05, -0.35, -0.1], [0.05, -0.25, -0.1], [0.05, -0.15, -0.05]]
        coords[13:17] = [[0.12, -0.28, 0.0], [0.12, -0.32, -0.1], [0.1, -0.22, -0.1], [0.08, -0.15, -0.05]]
        coords[17:21] = [[0.18, -0.25, 0.0], [0.18, -0.28, -0.1], [0.15, -0.2, -0.1], [0.12, -0.15, -0.05]]

    elif pattern_type == "AMBIGUOUS":  # Hybrid / in-between configuration
        coords = 0.5 * create_distinct_hand_result("A").hands[0].to_numpy() + 0.5 * create_distinct_hand_result("B").hands[0].to_numpy()

    if noise > 0.0:
        coords += np.random.normal(0.0, noise, size=coords.shape).astype(np.float32)

    landmarks = [LandmarkPoint(x=float(c[0]), y=float(c[1]), z=float(c[2])) for c in coords]
    hand = HandData(handedness="Right", confidence=0.99, landmarks=landmarks)
    return HandDetectionResult(hands=[hand], inference_time_ms=5.0)


class TestPredictionResultModel:
    """Test PredictionResult dataclass."""

    def test_prediction_result_properties(self):
        res = PredictionResult(
            label="HELLO",
            confidence=0.94,
            is_uncertain=False,
            raw_class="HELLO",
            raw_confidence=0.94,
            probabilities={"HELLO": 0.94, "YES": 0.06},
            latency_ms=1.2,
        )

        assert res.is_recognized is True
        assert res.label == "HELLO"
        assert res.confidence == 0.94

        d = res.to_dict()
        assert d["label"] == "HELLO"
        assert d["confidence"] == 0.94
        assert d["is_uncertain"] is False

    def test_uncertain_prediction_property(self):
        res = PredictionResult(
            label="Uncertain",
            confidence=0.52,
            is_uncertain=True,
            raw_class="HELLO",
            raw_confidence=0.52,
        )
        assert res.is_recognized is False
        assert res.is_uncertain is True


class TestModelTrainingAndInference:
    """Test full training, evaluation, thresholding, and inference pipeline."""

    def test_training_and_inference_lifecycle(self, tmp_path):
        vocab = VocabularyConfig()
        collector = DatasetCollector(base_dir=str(tmp_path), vocab_config=vocab)

        # Generate 25 distinct synthetic samples with slight variations for 3 classes
        for _ in range(25):
            collector.save_static_sample("HELLO", create_distinct_hand_result("A", noise=0.01))
            collector.save_static_sample("YES", create_distinct_hand_result("B", noise=0.01))
            collector.save_static_sample("NO", create_distinct_hand_result("C", noise=0.01))

        model_file = tmp_path / "models" / "static_gesture_model.joblib"
        trainer = StaticModelTrainer(
            model_type="random_forest",
            vocab_config=vocab,
            model_save_path=str(model_file),
        )

        # Train model
        metrics = trainer.train(
            processed_data_dir=str(tmp_path / "processed"),
            test_ratio=0.20,
            val_ratio=0.10,
        )

        assert metrics["accuracy"] >= 0.90
        assert metrics["num_classes"] == 3
        assert metrics["total_samples"] == 75
        assert model_file.exists()

        # Load trained model in StaticGestureClassifier
        classifier = StaticGestureClassifier(
            model_path=str(model_file),
            min_confidence=0.70,
        )
        assert classifier.is_loaded is True

        # Test prediction for class A (HELLO)
        res_a = classifier.predict(create_distinct_hand_result("A"))
        assert res_a.label == "HELLO"
        assert res_a.confidence >= 0.70
        assert res_a.is_uncertain is False

        # Test prediction for class B (YES)
        res_b = classifier.predict(create_distinct_hand_result("B"))
        assert res_b.label == "YES"
        assert res_b.confidence >= 0.70
        assert res_b.is_uncertain is False

        # Test prediction for class C (NO)
        res_c = classifier.predict(create_distinct_hand_result("C"))
        assert res_c.label == "NO"
        assert res_c.confidence >= 0.70
        assert res_c.is_uncertain is False

        # Test Empty Hand Result
        res_empty = classifier.predict(HandDetectionResult(hands=[]))
        assert res_empty.label == "No Hand Detected"
        assert res_empty.confidence == 0.0
        assert res_empty.is_uncertain is True

        # Test Thresholding with ambiguous input
        res_ambiguous = classifier.predict(create_distinct_hand_result("AMBIGUOUS"))
        if res_ambiguous.confidence < 0.70:
            assert res_ambiguous.label == "Uncertain"
            assert res_ambiguous.is_uncertain is True

        # Test setting threshold higher than max probability
        strict_classifier = StaticGestureClassifier(
            model_path=str(model_file),
            min_confidence=1.01,  # Threshold higher than 1.0 forces Uncertain
        )
        res_strict = strict_classifier.predict(create_distinct_hand_result("A"))
        assert res_strict.label == "Uncertain"
        assert res_strict.is_uncertain is True
        assert res_strict.raw_class == "HELLO"

    def test_uninitialized_classifier(self, tmp_path):
        non_existent = tmp_path / "non_existent.joblib"
        classifier = StaticGestureClassifier(model_path=str(non_existent))
        assert classifier.is_loaded is False

        res = classifier.predict(create_distinct_hand_result("A"))
        assert res.label == "Model Not Loaded"
        assert res.is_uncertain is True

    def test_train_on_empty_directory_raises(self, tmp_path):
        empty_dir = tmp_path / "empty_processed"
        empty_dir.mkdir(parents=True, exist_ok=True)

        trainer = StaticModelTrainer(model_save_path=str(tmp_path / "model.joblib"))
        with pytest.raises(ValueError):
            trainer.train(processed_data_dir=str(empty_dir))
