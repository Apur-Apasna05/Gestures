"""
Dataset Exporter and Consolidation Module for Samvaad.

Compiles individual saved sample files into consolidated numpy training matrices (X, y),
generates stratified train/test/val splits, and saves label encoding mappings.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from backend.config.vocabulary import VocabularyConfig, vocabulary_config

logger = logging.getLogger(__name__)


def load_static_dataset(
    processed_dir: str = "data/processed",
    vocab_config: Optional[VocabularyConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Load and concatenate all individual static feature files into monolithic X and y arrays.

    Args:
        processed_dir: Path to directory containing label subfolders with .npy files.
        vocab_config: Optional VocabularyConfig.

    Returns:
        Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
            - X: 2D float32 array of shape (N_samples, 126)
            - y: 1D int32 array of shape (N_samples,)
            - label_map: Dict mapping class names to integer indices
    """
    base_path = Path(processed_dir)
    vocab = vocab_config or vocabulary_config
    label_map = vocab.get_static_label_map()

    x_list: List[np.ndarray] = []
    y_list: List[int] = []

    for label, class_idx in label_map.items():
        class_folder = base_path / label
        if not class_folder.exists():
            continue

        sample_files = list(class_folder.glob("*.npy"))
        for file_path in sample_files:
            try:
                feat = np.load(str(file_path))
                if feat.shape == (126,) or feat.shape == (63,):
                    if feat.shape == (63,):
                        # Pad to 126 for consistency if single-hand
                        padded = np.zeros(126, dtype=np.float32)
                        padded[63:126] = feat
                        feat = padded
                    x_list.append(feat)
                    y_list.append(class_idx)
            except Exception as e:
                logger.warning("Could not read sample file %s: %s", file_path, e)

    if not x_list:
        return np.zeros((0, 126), dtype=np.float32), np.zeros(0, dtype=np.int32), label_map

    X = np.array(x_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    logger.info(
        "Consolidated static dataset loaded: %d samples across %d classes (feature dim: %d)",
        X.shape[0],
        len(np.unique(y)),
        X.shape[1],
    )

    return X, y, label_map


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform stratified split of dataset into train, validation, and test partitions.

    Args:
        X: Feature matrix of shape (N, D).
        y: Label array of shape (N,).
        test_ratio: Fraction reserved for test set.
        val_ratio: Fraction reserved for validation set.
        seed: Random seed for deterministic reproducibility.

    Returns:
        (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    if len(X) == 0:
        empty_x = np.zeros((0, X.shape[1] if X.ndim > 1 else 0), dtype=np.float32)
        empty_y = np.zeros(0, dtype=np.int32)
        return empty_x, empty_y, empty_x, empty_y, empty_x, empty_y

    np.random.seed(seed)
    unique_classes = np.unique(y)

    train_indices: List[int] = []
    val_indices: List[int] = []
    test_indices: List[int] = []

    for cls in unique_classes:
        cls_idx = np.where(y == cls)[0]
        np.random.shuffle(cls_idx)
        n_cls = len(cls_idx)

        n_test = max(1, int(n_cls * test_ratio)) if n_cls >= 5 else int(n_cls * test_ratio)
        n_val = max(1, int(n_cls * val_ratio)) if n_cls >= 10 else int(n_cls * val_ratio)
        n_train = n_cls - n_test - n_val

        if n_train < 1:
            n_train = max(1, n_cls - 1)
            n_test = n_cls - n_train
            n_val = 0

        test_indices.extend(cls_idx[:n_test])
        val_indices.extend(cls_idx[n_test : n_test + n_val])
        train_indices.extend(cls_idx[n_test + n_val :])

    train_idx = np.array(train_indices)
    val_idx = np.array(val_indices)
    test_idx = np.array(test_indices)

    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)
    np.random.shuffle(test_idx)

    return (
        X[train_idx],
        y[train_idx],
        X[val_idx],
        y[val_idx],
        X[test_idx],
        y[test_idx],
    )


def export_consolidated_dataset(
    processed_dir: str = "data/processed",
    output_dir: str = "data/processed",
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
) -> Dict[str, str]:
    """
    Compile and export static dataset partitions and label map to disk.

    Outputs:
    - data/processed/dataset_bundle.npz (X_train, y_train, X_val, y_val, X_test, y_test)
    - data/processed/label_map.json
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    X, y, label_map = load_static_dataset(processed_dir)

    if len(X) == 0:
        logger.warning("No samples found to export.")
        return {}

    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(
        X, y, test_ratio=test_ratio, val_ratio=val_ratio
    )

    npz_path = out_path / "dataset_bundle.npz"
    np.savez_compressed(
        str(npz_path),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    label_map_path = out_path / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    logger.info(
        "Dataset exported successfully! Train: %d, Val: %d, Test: %d -> %s",
        len(X_train),
        len(X_val),
        len(X_test),
        npz_path,
    )

    return {
        "npz_bundle": str(npz_path),
        "label_map": str(label_map_path),
        "train_samples": str(len(X_train)),
        "val_samples": str(len(X_val)),
        "test_samples": str(len(X_test)),
    }
