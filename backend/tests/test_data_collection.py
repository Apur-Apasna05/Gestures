"""
Unit and Integration Tests for Samvaad Data Collection System (Phase 4).
"""

import json
from pathlib import Path
import numpy as np
import pytest

from backend.config.vocabulary import VocabularyConfig
from backend.hand_detection.models import LandmarkPoint, HandData, HandDetectionResult
from backend.data_collection.collector import DatasetCollector
from backend.data_collection.exporter import (
    load_static_dataset,
    split_dataset,
    export_consolidated_dataset,
)
from backend.data_collection.app import DataCollectionApp


def create_test_detection_result(handedness: str = "Right") -> HandDetectionResult:
    """Create synthetic HandDetectionResult with 21 landmarks."""
    landmarks = [
        LandmarkPoint(x=0.05 * i, y=0.05 * i, z=-0.01 * i)
        for i in range(21)
    ]
    hand = HandData(handedness=handedness, confidence=0.97, landmarks=landmarks)
    return HandDetectionResult(hands=[hand], inference_time_ms=7.5)


class TestVocabularyConfig:
    """Test vocabulary configuration and label management."""

    def test_default_vocabulary(self):
        vocab = VocabularyConfig()
        assert "HELLO" in vocab.static_classes
        assert "YES" in vocab.static_classes
        assert "NO" in vocab.static_classes
        assert vocab.num_static_classes >= 10
        assert vocab.num_dynamic_classes >= 2

    def test_label_mappings(self):
        vocab = VocabularyConfig()
        label_map = vocab.get_static_label_map()
        assert label_map["HELLO"] == 0
        assert label_map["YES"] == 1

    def test_add_label(self):
        vocab = VocabularyConfig()
        added = vocab.add_static_label("CUSTOM_SIGN")
        assert added is True
        assert "CUSTOM_SIGN" in vocab.static_classes
        # Adding duplicate returns False
        assert vocab.add_static_label("CUSTOM_SIGN") is False


class TestDatasetCollector:
    """Test DatasetCollector file operations and structured storage."""

    def test_collector_initialization_creates_dirs(self, tmp_path):
        vocab = VocabularyConfig()
        collector = DatasetCollector(base_dir=str(tmp_path), vocab_config=vocab)

        assert (tmp_path / "raw").exists()
        assert (tmp_path / "processed").exists()
        assert (tmp_path / "sequences").exists()
        assert (tmp_path / "metadata").exists()

        for label in vocab.static_classes:
            assert (tmp_path / "raw" / label).exists()
            assert (tmp_path / "processed" / label).exists()

    def test_save_static_sample_success(self, tmp_path):
        vocab = VocabularyConfig()
        collector = DatasetCollector(base_dir=str(tmp_path), vocab_config=vocab)

        det_result = create_test_detection_result("Right")
        receipt = collector.save_static_sample("HELLO", det_result, user_id="test_user")

        assert receipt["label"] == "HELLO"
        assert receipt["total_for_class"] == 1
        assert Path(receipt["raw_path"]).exists()
        assert Path(receipt["processed_path"]).exists()

        # Verify JSON contents
        with open(receipt["raw_path"], "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        assert raw_data["label"] == "HELLO"
        assert raw_data["user_id"] == "test_user"
        assert raw_data["is_sequence"] is False
        assert len(raw_data["hands"]) == 1

        # Verify NPY feature array
        feat = np.load(receipt["processed_path"])
        assert feat.shape == (126,)
        assert feat.dtype == np.float32

        # Verify dataset summary file
        summary_path = tmp_path / "metadata" / "dataset_summary.json"
        assert summary_path.exists()
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        assert summary["total_static_samples"] == 1
        assert summary["static_classes"]["HELLO"] == 1

    def test_save_static_sample_no_hands_raises(self, tmp_path):
        collector = DatasetCollector(base_dir=str(tmp_path))
        empty_res = HandDetectionResult(hands=[])

        with pytest.raises(ValueError):
            collector.save_static_sample("HELLO", empty_res)

    def test_save_dynamic_sequence(self, tmp_path):
        vocab = VocabularyConfig()
        collector = DatasetCollector(base_dir=str(tmp_path), vocab_config=vocab)

        # Create sequence of 5 frames
        sequence = [create_test_detection_result() for _ in range(5)]
        receipt = collector.save_dynamic_sequence("HELLO_WAVE", sequence)

        assert receipt["label"] == "HELLO_WAVE"
        assert receipt["frame_count"] == 5
        assert Path(receipt["json_path"]).exists()
        assert Path(receipt["npy_path"]).exists()

        matrix = np.load(receipt["npy_path"])
        assert matrix.shape == (5, 126)
        assert matrix.dtype == np.float32


class TestDatasetExporter:
    """Test dataset consolidation and partitioning."""

    def test_export_and_split(self, tmp_path):
        vocab = VocabularyConfig()
        collector = DatasetCollector(base_dir=str(tmp_path), vocab_config=vocab)

        # Generate 10 synthetic samples for HELLO and 10 for YES
        for _ in range(10):
            collector.save_static_sample("HELLO", create_test_detection_result())
            collector.save_static_sample("YES", create_test_detection_result())

        proc_dir = tmp_path / "processed"
        X, y, label_map = load_static_dataset(str(proc_dir), vocab_config=vocab)

        assert X.shape == (20, 126)
        assert y.shape == (20,)
        assert len(np.unique(y)) == 2

        # Split dataset
        X_tr, y_tr, X_val, y_val, X_te, y_te = split_dataset(
            X, y, test_ratio=0.2, val_ratio=0.1, seed=42
        )

        assert len(X_tr) + len(X_val) + len(X_te) == 20
        assert len(X_tr) > 0
        assert len(X_te) > 0

        # Test bundle export
        bundle = export_consolidated_dataset(
            processed_dir=str(proc_dir),
            output_dir=str(proc_dir),
            test_ratio=0.2,
            val_ratio=0.1,
        )

        assert Path(bundle["npz_bundle"]).exists()
        assert Path(bundle["label_map"]).exists()

        # Load bundle and verify
        data = np.load(bundle["npz_bundle"])
        assert "X_train" in data
        assert "y_train" in data
        assert "X_test" in data
        assert "y_test" in data


class TestDataCollectionAppLogic:
    """Test state transitions of DataCollectionApp."""

    def test_app_state_and_navigation(self):
        vocab = VocabularyConfig()
        app = DataCollectionApp(vocab=vocab)

        assert app.current_label == "HELLO"
        assert app.mode == "STATIC"

        app.next_label()
        assert app.current_label == "YES"

        app.prev_label()
        assert app.current_label == "HELLO"

        app.toggle_mode()
        assert app.mode == "SEQUENCE"
        assert app.current_label == "HELLO_WAVE"

        app.toggle_mode()
        assert app.mode == "STATIC"
        assert app.current_label == "HELLO"
