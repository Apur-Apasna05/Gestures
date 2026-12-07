"""
Dynamic Sequence Model Trainer and Evaluation Pipeline for Samvaad.

Trains PyTorch GRU / LSTM recurrent networks on temporal sign gesture sequences,
computes sequence-level evaluation metrics, and persists checkpoint bundles.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from backend.config.vocabulary import VocabularyConfig, vocabulary_config
from backend.dynamic_gesture.network import create_dynamic_model
from backend.data_collection.exporter import split_dataset

logger = logging.getLogger(__name__)


class SequenceGestureDataset(Dataset):
    """PyTorch Dataset wrapper for temporal gesture arrays (N, T, D)."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def load_dynamic_dataset(
    sequences_dir: str = "data/sequences",
    vocab_config: Optional[VocabularyConfig] = None,
    target_seq_len: int = 30,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Load all dynamic sequence .npy files from data/sequences/{label}/.

    Returns:
        X: (N, T, 126) float32 array
        y: (N,) int32 array
        label_map: Dict[str, int]
    """
    base_path = Path(sequences_dir)
    vocab = vocab_config or vocabulary_config
    label_map = vocab.get_dynamic_label_map()

    x_list: List[np.ndarray] = []
    y_list: List[int] = []

    for label, class_idx in label_map.items():
        label_folder = base_path / label
        if not label_folder.exists():
            continue

        seq_files = list(label_folder.glob("*.npy"))
        for seq_file in seq_files:
            try:
                matrix = np.load(str(seq_file))
                # Validate and adjust sequence shape
                if matrix.ndim == 2 and matrix.shape[1] == 126:
                    curr_len = matrix.shape[0]
                    if curr_len < target_seq_len:
                        # Pad preceding frames
                        padded = np.zeros((target_seq_len, 126), dtype=np.float32)
                        padded[target_seq_len - curr_len :] = matrix
                        matrix = padded
                    elif curr_len > target_seq_len:
                        # Take last target_seq_len frames
                        matrix = matrix[-target_seq_len:]

                    x_list.append(matrix.astype(np.float32))
                    y_list.append(class_idx)
            except Exception as e:
                logger.warning("Failed loading sequence %s: %s", seq_file, e)

    if not x_list:
        return np.zeros((0, target_seq_len, 126), dtype=np.float32), np.zeros(0, dtype=np.int32), label_map

    X = np.array(x_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y, label_map


class DynamicModelTrainer:
    """
    Trains and evaluates PyTorch GRU/LSTM models on sequence datasets.
    """

    def __init__(
        self,
        architecture: str = "gru",
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        vocab_config: Optional[VocabularyConfig] = None,
        model_save_path: str = "models/dynamic_gesture/dynamic_gesture_model.pt",
    ) -> None:
        self.architecture = architecture.lower()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.vocab = vocab_config or vocabulary_config
        self.model_save_path = Path(model_save_path)
        self.evaluation_report_path = self.model_save_path.parent / "dynamic_evaluation_report.json"

        self.model: Optional[nn.Module] = None
        self.label_map: Dict[str, int] = {}
        self.inv_label_map: Dict[int, str] = {}
        self.metrics: Dict[str, Any] = {}

    def train(
        self,
        sequences_dir: str = "data/sequences",
        epochs: int = 40,
        batch_size: int = 16,
        learning_rate: float = 1e-3,
        test_ratio: float = 0.20,
        val_ratio: float = 0.10,
    ) -> Dict[str, Any]:
        """Train recurrent network on dynamic sequence datasets."""
        X, y, label_map = load_dynamic_dataset(
            sequences_dir=sequences_dir,
            vocab_config=self.vocab,
            target_seq_len=self.vocab.sequence_length_frames,
        )

        if len(X) == 0:
            raise ValueError(f"No dynamic sequence samples found in {sequences_dir}.")

        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            raise ValueError(
                f"Dynamic model training requires at least 2 distinct classes. Found: {len(unique_classes)}"
            )

        self.label_map = label_map
        self.inv_label_map = {idx: label for label, idx in label_map.items()}

        X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(
            X, y, test_ratio=test_ratio, val_ratio=val_ratio, seed=42
        )

        train_dataset = SequenceGestureDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        eval_X = X_test if len(X_test) > 0 else X_val if len(X_val) > 0 else X_train
        eval_y = y_test if len(y_test) > 0 else y_val if len(y_val) > 0 else y_train

        num_classes = len(self.label_map)
        self.model = create_dynamic_model(
            architecture=self.architecture,
            input_size=126,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            num_classes=num_classes,
            dropout=self.dropout,
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)

        logger.info(
            "Starting PyTorch %s training (%d epochs, %d train sequences)...",
            self.architecture.upper(),
            epochs,
            len(X_train),
        )

        self.model.train()
        t_start = time.time()

        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
                avg_loss = total_loss / max(1, len(train_loader))
                logger.info("Epoch [%d/%d] - Loss: %.4f", epoch + 1, epochs, avg_loss)

        train_duration = time.time() - t_start

        # Evaluate model on test split
        self.model.eval()
        with torch.no_grad():
            test_tensor = torch.tensor(eval_X, dtype=torch.float32)
            test_logits = self.model(test_tensor)
            test_probs = torch.softmax(test_logits, dim=-1).numpy()
            y_pred = np.argmax(test_probs, axis=1)

        acc = float(accuracy_score(eval_y, y_pred))
        prec_macro = float(precision_score(eval_y, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(eval_y, y_pred, average="macro", zero_division=0))
        f1_mac = float(f1_score(eval_y, y_pred, average="macro", zero_division=0))
        cm = confusion_matrix(eval_y, y_pred).tolist()

        active_class_names = [self.inv_label_map[c] for c in unique_classes if c in self.inv_label_map]

        self.metrics = {
            "model_architecture": self.architecture,
            "target_language": self.vocab.target_language,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_sequences": int(len(X)),
            "train_sequences": int(len(X_train)),
            "val_sequences": int(len(X_val)),
            "test_sequences": int(len(X_test)),
            "num_classes": int(len(unique_classes)),
            "classes": active_class_names,
            "accuracy": round(acc, 4),
            "precision_macro": round(prec_macro, 4),
            "recall_macro": round(rec_macro, 4),
            "f1_macro": round(f1_mac, 4),
            "confusion_matrix": cm,
            "training_duration_sec": round(train_duration, 2),
        }

        logger.info("=" * 60)
        logger.info("DYNAMIC MODEL EVALUATION (%s):", self.architecture.upper())
        logger.info("  Sequence Accuracy:    %.2f%%", acc * 100.0)
        logger.info("  Macro Precision:      %.2f%%", prec_macro * 100.0)
        logger.info("  Macro Recall:         %.2f%%", rec_macro * 100.0)
        logger.info("  Macro F1 Score:       %.2f%%", f1_mac * 100.0)
        logger.info("=" * 60)

        self.save_checkpoint()
        return self.metrics

    def save_checkpoint(self) -> None:
        """Save PyTorch checkpoint and JSON evaluation report."""
        if self.model is None:
            raise RuntimeError("No trained model to save.")

        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "architecture": self.architecture,
            "input_size": 126,
            "hidden_size": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_classes": len(self.label_map),
            "dropout": self.dropout,
            "label_map": self.label_map,
            "inv_label_map": self.inv_label_map,
            "sequence_length": self.vocab.sequence_length_frames,
            "metrics": self.metrics,
        }

        torch.save(checkpoint, str(self.model_save_path))
        logger.info("Dynamic model checkpoint saved to: %s", self.model_save_path.resolve())

        with open(self.evaluation_report_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2)
        logger.info("Dynamic evaluation report saved to: %s", self.evaluation_report_path.resolve())
