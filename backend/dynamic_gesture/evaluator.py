"""
Evaluation and Benchmarking Engine for Dynamic Recurrent Sign Models (Phase 17).
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from backend.dynamic_gesture.network import DynamicSignGRU

logger = logging.getLogger(__name__)


class DynamicModelEvaluator:
    """
    Evaluates PyTorch dynamic gesture models and computes comprehensive performance metrics.
    """

    def __init__(self, model: torch.nn.Module, label_map: Dict[str, int]) -> None:
        self.model = model
        self.label_map = label_map
        self.inv_label_map = {v: k for k, v in label_map.items()}
        self.model.eval()

    def evaluate(self, sequences: np.ndarray, labels: np.ndarray) -> Dict:
        """
        Run inference evaluation over a test dataset.

        Args:
            sequences: Array of shape (N, T, D).
            labels: 1D array of ground-truth integer class IDs of shape (N,).

        Returns:
            Dict of accuracy, macro F1, per-class metrics, confusion matrix, and latency.
        """
        N = len(sequences)
        if N == 0:
            return {"error": "Empty evaluation dataset"}

        tensor_x = torch.from_numpy(sequences).float()
        t_start = time.perf_counter()

        with torch.no_grad():
            logits = self.model(tensor_x)
            probabilities = torch.softmax(logits, dim=1).numpy()

        elapsed = time.perf_counter() - t_start
        latency_ms_per_seq = (elapsed / N) * 1000.0

        predictions = np.argmax(probabilities, axis=1)

        accuracy = float(accuracy_score(labels, predictions))
        class_names = [self.inv_label_map.get(i, f"CLASS_{i}") for i in sorted(self.inv_label_map.keys())]

        report = classification_report(
            labels,
            predictions,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        conf_matrix = confusion_matrix(labels, predictions).tolist()

        result = {
            "num_samples": N,
            "accuracy": round(accuracy, 4),
            "macro_f1": round(report.get("macro avg", {}).get("f1-score", 0.0), 4),
            "weighted_f1": round(report.get("weighted avg", {}).get("f1-score", 0.0), 4),
            "latency_ms_per_seq": round(latency_ms_per_seq, 2),
            "classification_report": report,
            "confusion_matrix": conf_matrix,
            "classes": class_names,
        }

        logger.info("Evaluation complete: Accuracy=%.2f%%, Macro F1=%.2f, Latency=%.2fms",
                    accuracy * 100, result["macro_f1"], latency_ms_per_seq)
        return result

    def save_report(self, report: Dict, output_path: str = "models/dynamic_gesture/dynamic_evaluation_report.json") -> None:
        """Save evaluation metrics to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logger.info("Evaluation report saved to %s", output_path)
