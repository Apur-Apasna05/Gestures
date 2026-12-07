"""
Dataset Collector Engine for Samvaad.

Handles persistent storage of raw landmark JSONs, normalized feature arrays,
dynamic sequence recordings, and dataset manifest summaries.
"""

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

from backend.config.vocabulary import VocabularyConfig, vocabulary_config
from backend.hand_detection.models import HandDetectionResult
from backend.preprocessing.feature_extractor import (
    extract_multi_hand_features,
    extract_sequence_features,
)

logger = logging.getLogger(__name__)


class DatasetCollector:
    """
    Manages data collection operations, structured storage, and dataset metadata.
    """

    def __init__(
        self,
        base_dir: str = "data",
        vocab_config: Optional[VocabularyConfig] = None,
        collector_name: str = "default_collector",
    ) -> None:
        self.base_dir = Path(base_dir)
        self.raw_dir = self.base_dir / "raw"
        self.processed_dir = self.base_dir / "processed"
        self.sequences_dir = self.base_dir / "sequences"
        self.metadata_dir = self.base_dir / "metadata"

        self.vocab = vocab_config or vocabulary_config
        self.collector_name = collector_name
        self.session_id = f"session_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        self._ensure_directories()
        self._sample_counts: Dict[str, int] = self._load_existing_counts()

        logger.info(
            "DatasetCollector initialized. (Session: %s, Base Directory: %s)",
            self.session_id,
            self.base_dir.resolve(),
        )

    def _ensure_directories(self) -> None:
        """Create standard dataset directory hierarchy."""
        for directory in (self.raw_dir, self.processed_dir, self.sequences_dir, self.metadata_dir):
            directory.mkdir(parents=True, exist_ok=True)

        # Create subfolders for each vocabulary class
        for label in self.vocab.static_classes:
            (self.raw_dir / label).mkdir(parents=True, exist_ok=True)
            (self.processed_dir / label).mkdir(parents=True, exist_ok=True)

        for label in self.vocab.dynamic_classes:
            (self.sequences_dir / label).mkdir(parents=True, exist_ok=True)

    def _load_existing_counts(self) -> Dict[str, int]:
        """Scan directories to compute current sample counts per label."""
        counts = {}
        for label in self.vocab.static_classes:
            label_proc_dir = self.processed_dir / label
            if label_proc_dir.exists():
                counts[label] = len(list(label_proc_dir.glob("*.npy")))
            else:
                counts[label] = 0

        for label in self.vocab.dynamic_classes:
            label_seq_dir = self.sequences_dir / label
            if label_seq_dir.exists():
                counts[label] = len(list(label_seq_dir.glob("*.npy")))
            else:
                counts[label] = 0

        return counts

    def get_sample_count(self, label: str) -> int:
        """Get number of saved samples for a specific label."""
        return self._sample_counts.get(label, 0)

    def get_all_counts(self) -> Dict[str, int]:
        """Return a copy of all current sample counts."""
        return dict(self._sample_counts)

    def save_static_sample(
        self,
        label: str,
        detection_result: HandDetectionResult,
        user_id: Optional[str] = None,
    ) -> dict:
        """
        Save a single static gesture sample.

        Stores:
        1. Raw JSON: landmark positions, handedness, timestamp, session metadata in data/raw/{label}/
        2. Processed NPY: 126-dim normalized feature array in data/processed/{label}/

        Args:
            label: Class label (e.g. 'HELLO', 'YES').
            detection_result: Active HandDetectionResult from HandDetector.
            user_id: Optional user identifier.

        Returns:
            dict: Metadata receipt of saved sample.

        Raises:
            ValueError: If no hands were detected in detection_result.
        """
        if not detection_result.has_hands:
            raise ValueError(f"Cannot save sample for '{label}': No hands detected in frame.")

        sample_id = f"sample_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        timestamp = time.time()
        effective_user = user_id or self.collector_name

        # Ensure label directory exists
        (self.raw_dir / label).mkdir(parents=True, exist_ok=True)
        (self.processed_dir / label).mkdir(parents=True, exist_ok=True)

        # 1. Raw Landmark JSON
        raw_metadata = {
            "sample_id": sample_id,
            "label": label,
            "target_language": self.vocab.target_language,
            "session_id": self.session_id,
            "collector": self.collector_name,
            "user_id": effective_user,
            "timestamp": timestamp,
            "is_sequence": False,
            "detected_hands_count": detection_result.detected_count,
            "hands": [hand.to_dict() for hand in detection_result.hands],
        }

        raw_file_path = self.raw_dir / label / f"{sample_id}.json"
        with open(raw_file_path, "w", encoding="utf-8") as f:
            json.dump(raw_metadata, f, indent=2)

        # 2. Normalized Feature Array (.npy)
        features_126, presence_mask = extract_multi_hand_features(detection_result)
        processed_file_path = self.processed_dir / label / f"{sample_id}.npy"
        np.save(str(processed_file_path), features_126)

        # 3. Update in-memory count and save summary
        self._sample_counts[label] = self._sample_counts.get(label, 0) + 1
        self._save_dataset_summary()

        logger.info(
            "Saved static sample '%s' #%d (ID: %s)",
            label,
            self._sample_counts[label],
            sample_id,
        )

        return {
            "sample_id": sample_id,
            "label": label,
            "raw_path": str(raw_file_path),
            "processed_path": str(processed_file_path),
            "total_for_class": self._sample_counts[label],
        }

    def save_dynamic_sequence(
        self,
        label: str,
        sequence_results: List[HandDetectionResult],
        user_id: Optional[str] = None,
    ) -> dict:
        """
        Save a temporal sequence of frames for dynamic signs.

        Stores:
        1. Raw JSON sequence of landmarks in data/sequences/{label}/{sequence_id}.json
        2. Normalized (T, 126) numpy matrix in data/sequences/{label}/{sequence_id}.npy

        Args:
            label: Dynamic class label (e.g. 'HELLO_WAVE').
            sequence_results: List of HandDetectionResult objects over T frames.
            user_id: Optional user identifier.

        Returns:
            dict: Metadata receipt of saved sequence.
        """
        if not sequence_results:
            raise ValueError(f"Cannot save empty sequence for '{label}'.")

        sequence_id = f"seq_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        timestamp = time.time()
        effective_user = user_id or self.collector_name
        t_frames = len(sequence_results)

        (self.sequences_dir / label).mkdir(parents=True, exist_ok=True)

        # 1. Raw JSON Sequence
        raw_metadata = {
            "sequence_id": sequence_id,
            "label": label,
            "target_language": self.vocab.target_language,
            "session_id": self.session_id,
            "collector": self.collector_name,
            "user_id": effective_user,
            "timestamp": timestamp,
            "is_sequence": True,
            "frame_count": t_frames,
            "frames": [
                {
                    "frame_idx": idx,
                    "hands": [hand.to_dict() for hand in frame_res.hands] if frame_res else [],
                }
                for idx, frame_res in enumerate(sequence_results)
            ],
        }

        seq_json_path = self.sequences_dir / label / f"{sequence_id}.json"
        with open(seq_json_path, "w", encoding="utf-8") as f:
            json.dump(raw_metadata, f, indent=2)

        # 2. Normalized Sequence Matrix (.npy) shape (T, 126)
        matrix = extract_sequence_features(sequence_results, mode="multi")
        seq_npy_path = self.sequences_dir / label / f"{sequence_id}.npy"
        np.save(str(seq_npy_path), matrix)

        # 3. Update counts
        self._sample_counts[label] = self._sample_counts.get(label, 0) + 1
        self._save_dataset_summary()

        logger.info(
            "Saved dynamic sequence '%s' #%d (ID: %s, Frames: %d)",
            label,
            self._sample_counts[label],
            sequence_id,
            t_frames,
        )

        return {
            "sequence_id": sequence_id,
            "label": label,
            "json_path": str(seq_json_path),
            "npy_path": str(seq_npy_path),
            "frame_count": t_frames,
            "total_for_class": self._sample_counts[label],
        }

    def _save_dataset_summary(self) -> None:
        """Write metadata manifest summary to data/metadata/dataset_summary.json."""
        summary = {
            "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target_language": self.vocab.target_language,
            "total_static_samples": sum(
                self._sample_counts.get(l, 0) for l in self.vocab.static_classes
            ),
            "total_dynamic_sequences": sum(
                self._sample_counts.get(l, 0) for l in self.vocab.dynamic_classes
            ),
            "static_classes": {
                label: self._sample_counts.get(label, 0) for label in self.vocab.static_classes
            },
            "dynamic_classes": {
                label: self._sample_counts.get(label, 0) for label in self.vocab.dynamic_classes
            },
            "target_per_class": self.vocab.samples_per_class_target,
        }

        summary_path = self.metadata_dir / "dataset_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
