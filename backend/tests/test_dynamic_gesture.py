"""
Unit and Integration Tests for Samvaad Dynamic Sign Recognition Module (Phase 7).
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from backend.config.vocabulary import VocabularyConfig
from backend.hand_detection.models import LandmarkPoint, HandData, HandDetectionResult
from backend.dynamic_gesture.models import DynamicPredictionResult
from backend.dynamic_gesture.buffer import SequenceBuffer
from backend.dynamic_gesture.network import DynamicSignGRU, DynamicSignLSTM, create_dynamic_model
from backend.dynamic_gesture.classifier import DynamicGestureClassifier
from backend.dynamic_gesture.trainer import DynamicModelTrainer
from backend.data_collection.collector import DatasetCollector


def create_dynamic_sequence_sample(pattern_type: str = "WAVE", t_steps: int = 30) -> list[HandDetectionResult]:
    """
    Generate synthetic temporal sequence of HandDetectionResults simulating continuous movement.
    Uses relative joint angular transformations to produce genuine landmark displacement.
    """
    sequence: list[HandDetectionResult] = []

    for t in range(t_steps):
        phase = 2.0 * np.pi * (t / float(t_steps))
        coords = np.zeros((21, 3), dtype=np.float32)

        if pattern_type == "WAVE":
            # Hand oscillating / rotating around wrist anchor (sinusoidal tilt)
            angle = 0.6 * np.sin(phase * 2.0)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            coords[0] = [0.0, 0.0, 0.0]
            # Open palm rotating
            for i in range(1, 21):
                base_x = 0.06 * ((i % 5) - 2)
                base_y = -0.08 * (i // 5 + 1)
                rot_x = base_x * cos_a - base_y * sin_a
                rot_y = base_x * sin_a + base_y * cos_a
                coords[i] = [rot_x, rot_y, 0.0]

        elif pattern_type == "COME_HERE":
            # Index finger flexing repeatedly up/down while hand is stationary
            flex = 0.5 * (1.0 + np.sin(phase * 3.0))
            coords[0] = [0.0, 0.0, 0.0]
            # Thumb curled
            coords[1:5] = [[-0.1, -0.1, 0.0], [-0.15, -0.2, 0.0], [-0.1, -0.2, 0.0], [-0.05, -0.2, 0.0]]
            # Index flexing from straight to fully hooked
            coords[5:9] = [
                [0.0, -0.3, 0.0],
                [0.0, -0.5 - (flex * 0.1), flex * -0.2],
                [0.0, -0.7 - (flex * 0.2), flex * -0.35],
                [0.0, -0.9 + (flex * 0.4), flex * -0.4],
            ]
            # Other fingers curled
            coords[9:13] = [[0.05, -0.2, 0.0], [0.05, -0.25, 0.0], [0.05, -0.25, 0.0], [0.05, -0.25, 0.0]]
            coords[13:17] = [[0.1, -0.2, 0.0], [0.1, -0.25, 0.0], [0.1, -0.25, 0.0], [0.1, -0.25, 0.0]]
            coords[17:21] = [[0.15, -0.2, 0.0], [0.15, -0.25, 0.0], [0.15, -0.25, 0.0], [0.15, -0.25, 0.0]]

        elif pattern_type == "STATIONARY":
            # Hand held completely still
            coords[0] = [0.0, 0.0, 0.0]
            for i in range(1, 21):
                coords[i] = [0.04 * ((i % 5) - 2), -0.06 * (i // 5 + 1), 0.0]

        landmarks = [LandmarkPoint(x=float(c[0]), y=float(c[1]), z=float(c[2])) for c in coords]
        hand = HandData(handedness="Right", confidence=0.98, landmarks=landmarks)
        sequence.append(HandDetectionResult(hands=[hand], inference_time_ms=5.0))

    return sequence


class TestSequenceBuffer:
    """Test SequenceBuffer sliding window and motion energy."""

    def test_buffer_push_and_capacity(self):
        buf = SequenceBuffer(capacity=10, feature_dim=126)
        assert buf.is_full is False
        assert buf.current_length == 0

        # Add 5 frames
        dummy_feat = np.ones(126, dtype=np.float32)
        for _ in range(5):
            buf.add_features(dummy_feat)

        assert buf.current_length == 5
        assert buf.is_full is False
        assert buf.fill_percentage == 0.5

        # Get sequence when partially filled should pad beginning
        seq = buf.get_sequence()
        assert seq.shape == (10, 126)
        assert np.all(seq[0] == 0.0)
        assert np.all(seq[-1] == 1.0)

        # Fill to capacity
        for _ in range(5):
            buf.add_features(dummy_feat)

        assert buf.is_full is True
        assert buf.current_length == 10

    def test_motion_energy_stationary_vs_moving(self):
        buf_still = SequenceBuffer(capacity=15, feature_dim=126)
        buf_move = SequenceBuffer(capacity=15, feature_dim=126)

        still_feat = np.ones(126, dtype=np.float32) * 0.5
        for _ in range(15):
            buf_still.add_features(still_feat)

        for t in range(15):
            move_feat = np.ones(126, dtype=np.float32) * (0.1 * t)
            buf_move.add_features(move_feat)

        energy_still = buf_still.compute_motion_energy()
        energy_move = buf_move.compute_motion_energy()

        assert energy_still == 0.0
        assert energy_move > 0.5


class TestNeuralNetworkArchitectures:
    """Test PyTorch GRU and LSTM network modules."""

    def test_gru_forward_shape(self):
        model = DynamicSignGRU(input_size=126, hidden_size=64, num_layers=2, num_classes=4)
        x = torch.randn(8, 30, 126)  # (Batch=8, SeqLen=30, Feat=126)
        logits = model(x)
        assert logits.shape == (8, 4)

    def test_lstm_forward_shape(self):
        model = DynamicSignLSTM(input_size=126, hidden_size=64, num_layers=2, num_classes=4)
        x = torch.randn(4, 30, 126)
        logits = model(x)
        assert logits.shape == (4, 4)

    def test_factory_function(self):
        gru = create_dynamic_model("gru", num_classes=3)
        lstm = create_dynamic_model("lstm", num_classes=3)
        assert isinstance(gru, DynamicSignGRU)
        assert isinstance(lstm, DynamicSignLSTM)


class TestDynamicModelTrainingAndInference:
    """Test full dynamic sequence model training, checkpointing, and inference."""

    def test_training_and_inference_lifecycle(self, tmp_path):
        vocab = VocabularyConfig(
            dynamic_classes=["HELLO_WAVE", "COME_HERE"],
            sequence_length_frames=20,
        )
        collector = DatasetCollector(base_dir=str(tmp_path), vocab_config=vocab)

        # Collect 20 synthetic sequences for HELLO_WAVE and 20 for COME_HERE
        for _ in range(20):
            seq_wave = create_dynamic_sequence_sample("WAVE", t_steps=20)
            seq_come = create_dynamic_sequence_sample("COME_HERE", t_steps=20)
            collector.save_dynamic_sequence("HELLO_WAVE", seq_wave)
            collector.save_dynamic_sequence("COME_HERE", seq_come)

        model_file = tmp_path / "models" / "dynamic_gesture_model.pt"
        trainer = DynamicModelTrainer(
            architecture="gru",
            hidden_dim=64,
            num_layers=1,
            vocab_config=vocab,
            model_save_path=str(model_file),
        )

        # Train model
        metrics = trainer.train(
            sequences_dir=str(tmp_path / "sequences"),
            epochs=30,
            batch_size=8,
            learning_rate=0.01,
            test_ratio=0.25,
            val_ratio=0.10,
        )

        assert metrics["accuracy"] >= 0.85
        assert metrics["num_classes"] == 2
        assert model_file.exists()

        # Load trained model in DynamicGestureClassifier
        classifier = DynamicGestureClassifier(
            model_path=str(model_file),
        )
        classifier.min_motion_energy = 0.05
        assert classifier.is_loaded is True

        # Test prediction on HELLO_WAVE sequence
        wave_seq = create_dynamic_sequence_sample("WAVE", t_steps=20)
        for frame_res in wave_seq:
            pred_wave = classifier.update_and_predict(frame_res)

        assert pred_wave.label == "HELLO_WAVE"
        assert pred_wave.is_active_motion is True
        assert pred_wave.confidence >= 0.70

        # Test prediction on COME_HERE sequence
        classifier.reset_buffer()
        come_seq = create_dynamic_sequence_sample("COME_HERE", t_steps=20)
        for frame_res in come_seq:
            pred_come = classifier.update_and_predict(frame_res)

        assert pred_come.label == "COME_HERE"
        assert pred_come.is_active_motion is True
        assert pred_come.confidence >= 0.70

        # Test Stationary Gating (Still hand)
        classifier.reset_buffer()
        still_seq = create_dynamic_sequence_sample("STATIONARY", t_steps=20)
        for frame_res in still_seq:
            pred_still = classifier.update_and_predict(frame_res)

        assert pred_still.label == "Stationary"
        assert pred_still.is_active_motion is False

    def test_uninitialized_dynamic_classifier(self, tmp_path):
        non_existent = tmp_path / "non_existent.pt"
        classifier = DynamicGestureClassifier(model_path=str(non_existent))
        assert classifier.is_loaded is False

        seq = np.zeros((30, 126), dtype=np.float32)
        res = classifier.predict_sequence(seq)
        assert res.label == "Model Not Loaded"
        assert res.is_uncertain is True
