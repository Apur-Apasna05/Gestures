"""
Sign Language MNIST Dataset Loader and Preprocessing Pipeline.

Loads 28x28 grayscale sign language alphabet images (A-Y) from the Kaggle
Sign Language MNIST dataset, applies data augmentation, and prepares PyTorch
and Scikit-learn data structures.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Sign Language MNIST class mapping (0-24 maps to letters A-Y, excluding J=9 and Z=25)
# Mapping: index -> Letter
MNIST_LABEL_MAP: Dict[int, str] = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "H", 8: "I",
    10: "K", 11: "L", 12: "M", 13: "N", 14: "O", 15: "P", 16: "Q", 17: "R",
    18: "S", 19: "T", 20: "U", 21: "V", 22: "W", 23: "X", 24: "Y"
}

# Dense index mapping (0 to 23 for neural network 24-way classification)
DENSE_CLASSES: List[str] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y"
]
CLASS_TO_DENSE: Dict[str, int] = {cls_name: i for i, cls_name in enumerate(DENSE_CLASSES)}
RAW_TO_DENSE: Dict[int, int] = {raw_lbl: CLASS_TO_DENSE[MNIST_LABEL_MAP[raw_lbl]] for raw_lbl in MNIST_LABEL_MAP}


def get_mnist_dataset_path() -> Path:
    """
    Retrieve local inbuilt Sign Language MNIST dataset path, or fallback to KaggleHub cache.
    """
    # 1. First check inbuilt project directory
    local_path = Path(__file__).resolve().parent.parent.parent / "data" / "mnist"
    if (local_path / "sign_mnist_train.csv").exists():
        return local_path

    # Check relative data/mnist
    rel_path = Path("data/mnist")
    if (rel_path / "sign_mnist_train.csv").exists():
        return rel_path

    # 2. Fallback to kagglehub if installed
    try:
        import kagglehub
        download_dir = kagglehub.dataset_download("datamunge/sign-language-mnist")
        return Path(download_dir)
    except Exception as e:
        logger.warning("Kagglehub download fallback unavailable: %s. Using %s", e, local_path)
        return local_path


class SignLanguageMNISTDataset(Dataset):
    """
    PyTorch Dataset for 28x28 Sign Language MNIST images.
    """

    def __init__(
        self,
        csv_path: Path,
        transform=None,
        is_train: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.transform = transform
        self.is_train = is_train

        logger.info("Loading Sign Language MNIST from: %s", self.csv_path)
        df = pd.read_csv(self.csv_path)

        # Labels (first column) and pixels (remaining 784 columns)
        raw_labels = df.iloc[:, 0].values
        self.pixels = df.iloc[:, 1:].values.astype(np.float32)

        # Map raw MNIST labels (0-24 with gap at 9) to dense targets (0-23)
        self.labels = np.array([RAW_TO_DENSE.get(lbl, 0) for lbl in raw_labels], dtype=np.int64)
        self.letter_labels = [MNIST_LABEL_MAP.get(lbl, "Unknown") for lbl in raw_labels]

        # Reshape to (N, 1, 28, 28) and normalize pixels to [0, 1]
        self.images = (self.pixels / 255.0).reshape(-1, 1, 28, 28)
        logger.info("Loaded %d samples across %d alphabet classes.", len(self.images), len(DENSE_CLASSES))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images[idx]
        label = self.labels[idx]

        # Apply simple on-the-fly numpy augmentation if training
        if self.is_train and np.random.rand() > 0.5:
            # Random horizontal shift or slight noise
            noise = np.random.normal(0, 0.02, img.shape).astype(np.float32)
            img = np.clip(img + noise, 0.0, 1.0)

        tensor_img = torch.tensor(img, dtype=torch.float32)
        return tensor_img, int(label)


def load_mnist_numpy_arrays(dataset_dir: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load train and test data as flat NumPy arrays for Scikit-learn models.

    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """
    base_path = dataset_dir or get_mnist_dataset_path()
    train_csv = base_path / "sign_mnist_train.csv"
    test_csv = base_path / "sign_mnist_test.csv"

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    y_train_raw = train_df.iloc[:, 0].values
    X_train = (train_df.iloc[:, 1:].values.astype(np.float32)) / 255.0
    y_train = np.array([RAW_TO_DENSE.get(lbl, 0) for lbl in y_train_raw], dtype=np.int64)

    y_test_raw = test_df.iloc[:, 0].values
    X_test = (test_df.iloc[:, 1:].values.astype(np.float32)) / 255.0
    y_test = np.array([RAW_TO_DENSE.get(lbl, 0) for lbl in y_test_raw], dtype=np.int64)

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    print("=" * 60)
    print("  Sign Language MNIST Dataset Loader Verification  ")
    print("=" * 60)

    dataset_path = get_mnist_dataset_path()
    print(f"Dataset path: {dataset_path}")

    train_csv = dataset_path / "sign_mnist_train.csv"
    test_csv = dataset_path / "sign_mnist_test.csv"

    if not train_csv.exists() or not test_csv.exists():
        print("ERROR: Dataset CSV files not found.")
        sys.exit(1)

    print("\n1. Loading PyTorch Dataset...")
    train_ds = SignLanguageMNISTDataset(train_csv, is_train=True)
    test_ds = SignLanguageMNISTDataset(test_csv, is_train=False)
    print(f"   Train samples: {len(train_ds)}")
    print(f"   Test samples:  {len(test_ds)}")

    sample_tensor, sample_label = train_ds[0]
    sample_letter = DENSE_CLASSES[sample_label]
    print(f"   Sample tensor shape: {sample_tensor.shape}, label: {sample_label} ({sample_letter})")

    print("\n2. Loading Flat NumPy Arrays (for Scikit-learn)...")
    X_train, y_train, X_test, y_test = load_mnist_numpy_arrays(dataset_path)
    print(f"   X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"   X_test shape:  {X_test.shape}, y_test shape:  {y_test.shape}")
    print(f"   Pixel value range: [{X_train.min():.1f}, {X_train.max():.1f}]")
    print(f"   Unique classes: {len(np.unique(y_train))} (expected 24)")

    print("\n[SUCCESS] Dataset verification completed successfully.")

