"""
Dynamic Gesture Classifier Inference Engine for Samvaad.

Processes temporal landmark buffers through PyTorch GRU/LSTM networks with
motion energy gating and confidence thresholding.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch

from backend.config.settings import DynamicModelSettings
from backend.hand_detection.models import HandDetectionResult
from backend.dynamic_gesture.buffer import SequenceBuffer
from backend.dynamic_gesture.network import create_dynamic_model
from backend.dynamic_gesture.models import DynamicPredictionResult

logger = logging.getLogger(__name__)


class DynamicGestureClassifier:
    """
    Inference engine for real-time dynamic gesture sequence recognition.
    """

    def __init__(
        self,
        config: Optional[DynamicModelSettings] = None,
        model_path: Optional[str] = None,
    ) -> None:
        self.config = config or DynamicModelSettings()
        self.model_path = Path(model_path or self.config.model_path)
        self.min_confidence = self.config.min_confidence_threshold
        self.min_motion_energy = self.config.min_motion_energy_threshold

        self.buffer = SequenceBuffer(
            capacity=self.config.sequence_length_frames,
            feature_dim=126,
        )

        self.model: Optional[torch.nn.Module] = None
        self.label_map: Dict[str, int] = {}
        self.inv_label_map: Dict[int, str] = {}
        self.is_loaded = False
        self.metadata: Dict = {}

        self._load_checkpoint()

    def _load_checkpoint(self) -> bool:
        """Load serialized PyTorch model checkpoint and configure sequence buffer."""
        if not self.model_path.exists():
            logger.warning("Dynamic gesture checkpoint not found at %s", self.model_path)
            self.is_loaded = False
            return False

        try:
            checkpoint = torch.load(str(self.model_path), map_location=torch.device("cpu"), weights_only=False)
            arch = checkpoint.get("architecture", "gru")
            input_size = checkpoint.get("input_size", 126)
            hidden_size = checkpoint.get("hidden_size", 128)
            num_layers = checkpoint.get("num_layers", 2)
            num_classes = checkpoint.get("num_classes", len(checkpoint.get("label_map", {})))
            dropout = checkpoint.get("dropout", 0.2)
            seq_len = checkpoint.get("sequence_length", self.config.sequence_length_frames)

            # Adapt sequence buffer capacity to model specification
            self.buffer = SequenceBuffer(capacity=seq_len, feature_dim=input_size)

            self.label_map = checkpoint.get("label_map", {})
            self.inv_label_map = checkpoint.get("inv_label_map", {})
            if not self.inv_label_map and self.label_map:
                self.inv_label_map = {v: k for k, v in self.label_map.items()}
            self.metadata = checkpoint.get("metrics", {})

            self.model = create_dynamic_model(
                architecture=arch,
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                num_classes=num_classes,
                dropout=dropout,
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            self.is_loaded = True
            logger.info(
                "Dynamic gesture model (%s) loaded from '%s' (%d classes, seq_len=%d)",
                arch.upper(),
                self.model_path.resolve(),
                len(self.inv_label_map),
                seq_len,
            )
            return True
        except Exception as e:
            logger.error("Failed loading dynamic model checkpoint: %s", e)
            self.is_loaded = False
            return False

    def predict_sequence(self, sequence_matrix: np.ndarray) -> DynamicPredictionResult:
        """
        Run inference on a (T, 126) temporal sequence matrix.

        Args:
            sequence_matrix: 2D numpy array of shape (T, 126).

        Returns:
            DynamicPredictionResult.
        """
        t_start = time.perf_counter()
        now_ts = time.time()

        if not self.is_loaded or self.model is None:
            return DynamicPredictionResult(
                label="Model Not Loaded",
                confidence=0.0,
                is_uncertain=True,
                motion_energy=0.0,
                is_active_motion=False,
                latency_ms=0.0,
                timestamp=now_ts,
            )

        # Compute Motion Energy
        if sequence_matrix.ndim == 2 and sequence_matrix.shape[0] > 1:
            deltas = np.diff(sequence_matrix, axis=0)
            motion_energy = float(np.mean(np.linalg.norm(deltas, axis=1)))
        else:
            motion_energy = 0.0

        is_active_motion = motion_energy >= self.min_motion_energy

        # If motion energy is low, hand is stationary
        if not is_active_motion:
            return DynamicPredictionResult(
                label="Stationary",
                confidence=0.0,
                is_uncertain=False,
                motion_energy=motion_energy,
                is_active_motion=False,
                buffer_fill_pct=1.0,
                raw_class="Stationary",
                raw_confidence=0.0,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                timestamp=now_ts,
            )

        input_tensor = torch.tensor(np.expand_dims(sequence_matrix, axis=0), dtype=torch.float32)

        try:
            with torch.no_grad():
                logits = self.model(input_tensor)
                probs = torch.softmax(logits, dim=-1).numpy()[0]

            best_idx = int(np.argmax(probs))
            raw_confidence = float(probs[best_idx])
            raw_label = self.inv_label_map.get(best_idx, f"DYNAMIC_CLASS_{best_idx}")

            prob_dict = {
                self.inv_label_map.get(idx, f"CLASS_{idx}"): float(p)
                for idx, p in enumerate(probs)
            }

            if raw_confidence < self.min_confidence:
                final_label = "Uncertain"
                is_uncertain = True
            else:
                final_label = raw_label
                is_uncertain = False

            latency = (time.perf_counter() - t_start) * 1000.0

            return DynamicPredictionResult(
                label=final_label,
                confidence=raw_confidence,
                is_uncertain=is_uncertain,
                motion_energy=motion_energy,
                is_active_motion=True,
                buffer_fill_pct=1.0,
                raw_class=raw_label,
                raw_confidence=raw_confidence,
                probabilities=prob_dict,
                latency_ms=latency,
                timestamp=now_ts,
            )

        except Exception as e:
            logger.error("Error during dynamic sequence inference: %s", e)
            return DynamicPredictionResult(
                label="Inference Error",
                confidence=0.0,
                is_uncertain=True,
                motion_energy=motion_energy,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                timestamp=now_ts,
            )

    def update_and_predict(self, result: Optional[HandDetectionResult]) -> DynamicPredictionResult:
        """
        Incorporate new live camera frame and run dynamic sequence inference.

        Args:
            result: HandDetectionResult from HandDetector.

        Returns:
            DynamicPredictionResult.
        """
        self.buffer.add_detection_result(result)
        now_ts = time.time()

        if not self.buffer.has_active_hand:
            return DynamicPredictionResult(
                label="No Hand Detected",
                confidence=0.0,
                is_uncertain=True,
                motion_energy=0.0,
                is_active_motion=False,
                buffer_fill_pct=self.buffer.fill_percentage,
                latency_ms=0.0,
                timestamp=now_ts,
            )

        if not self.buffer.is_full:
            return DynamicPredictionResult(
                label="Buffering...",
                confidence=0.0,
                is_uncertain=True,
                motion_energy=self.buffer.compute_motion_energy(),
                is_active_motion=False,
                buffer_fill_pct=self.buffer.fill_percentage,
                latency_ms=0.0,
                timestamp=now_ts,
            )

        seq_mat = self.buffer.get_sequence()
        return self.predict_sequence(seq_mat)

    def reset_buffer(self) -> None:
        """Clear temporal buffer history."""
        self.buffer.reset()
