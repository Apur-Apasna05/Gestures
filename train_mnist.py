"""
Sign Language MNIST Model Trainer Runner.

Downloads and trains deep learning CNN and Random Forest models on the
Kaggle Sign Language MNIST dataset (28x28 grayscale sign alphabet).
"""

import logging
import sys
from pathlib import Path

# Ensure project root is on Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.data_collection.mnist_dataset import get_mnist_dataset_path
from backend.gesture_recognition.mnist_cnn import train_sign_mnist_cnn
from backend.gesture_recognition.mnist_rf import train_sign_mnist_rf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    print("=" * 65)
    print("  SAMVAAD — Sign Language MNIST Model Training Pipeline  ")
    print("=" * 65)

    dataset_path = get_mnist_dataset_path()
    print(f"Dataset path: {dataset_path}")

    # 1. Train PyTorch Deep CNN
    print("\n--- Training Deep 2D CNN (PyTorch) ---")
    cnn_model, cnn_metrics = train_sign_mnist_cnn(
        dataset_dir=dataset_path,
        epochs=8,
        batch_size=64,
        lr=1e-3,
    )
    print(f"CNN Final Test Accuracy: {cnn_metrics['test_accuracy']:.2f}%")

    # 2. Train Random Forest Baseline
    print("\n--- Training Random Forest Baseline (Scikit-Learn) ---")
    rf_model, rf_metrics = train_sign_mnist_rf(
        dataset_dir=dataset_path,
        n_estimators=100,
    )
    print(f"Random Forest Test Accuracy: {rf_metrics['test_accuracy']:.2f}%")

    print("\n" + "=" * 65)
    print("  Training Complete! Model artifacts saved in models/gesture/ ")
    print("=" * 65)


if __name__ == "__main__":
    main()
