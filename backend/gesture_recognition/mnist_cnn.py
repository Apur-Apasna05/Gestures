"""
Convolutional Neural Network (CNN) Architecture for Sign Language MNIST.

Trained on 28x28 grayscale sign language alphabet images (A-Y) with BatchNorm,
Dropout regularization, and high-precision Softmax classification.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from backend.data_collection.mnist_dataset import (
    DENSE_CLASSES,
    SignLanguageMNISTDataset,
    get_mnist_dataset_path,
)

logger = logging.getLogger(__name__)


class SignLanguageCNN(nn.Module):
    """
    2D Deep Convolutional Neural Network for 28x28 Sign Language Alphabet Classification.
    """

    def __init__(self, num_classes: int = 24) -> None:
        super().__init__()
        self.num_classes = num_classes

        # Feature Extraction Layers
        self.features = nn.Sequential(
            # Block 1: 1x28x28 -> 32x14x14
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: 32x14x14 -> 64x7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: 64x7x7 -> 128x3x3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.25),
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Tensor of shape (B, 1, 28, 28) with values normalized in [0, 1].
        Returns:
            Logits tensor of shape (B, 24).
        """
        feats = self.features(x)
        logits = self.classifier(feats)
        return logits


def train_sign_mnist_cnn(
    dataset_dir: Optional[Path] = None,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    save_path: Optional[Path] = None,
) -> Tuple[SignLanguageCNN, Dict[str, float]]:
    """
    Train SignLanguageCNN on Kaggle Sign Language MNIST dataset.

    Returns:
        Tuple of (trained_model, evaluation_metrics_dict).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training Sign Language MNIST CNN on device: %s", device)

    base_path = dataset_dir or get_mnist_dataset_path()
    train_csv = base_path / "sign_mnist_train.csv"
    test_csv = base_path / "sign_mnist_test.csv"

    train_dataset = SignLanguageMNISTDataset(train_csv, is_train=True)
    test_dataset = SignLanguageMNISTDataset(test_csv, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = SignLanguageCNN(num_classes=len(DENSE_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    logger.info("Starting training loop for %d epochs...", epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(targets)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == targets).sum().item()
            total += len(targets)

        scheduler.step()
        train_acc = (correct / total) * 100.0
        avg_loss = total_loss / total

        # Evaluate on test set
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for images, targets in test_loader:
                images = images.to(device)
                targets = targets.to(device)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
                test_correct += (preds == targets).sum().item()
                test_total += len(targets)

        test_acc = (test_correct / test_total) * 100.0
        logger.info(
            "Epoch %d/%d — Loss: %.4f | Train Acc: %.2f%% | Test Acc: %.2f%%",
            epoch, epochs, avg_loss, train_acc, test_acc
        )

    # Save model artifact
    target_path = Path(save_path or "models/gesture/sign_language_mnist_cnn.pt")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "classes": DENSE_CLASSES,
        "num_classes": len(DENSE_CLASSES),
        "test_acc": test_acc,
    }, str(target_path))
    logger.info("Saved trained Sign Language MNIST CNN to: %s (Test Acc: %.2f%%)", target_path, test_acc)

    metrics = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "epochs": float(epochs),
    }
    return model, metrics
