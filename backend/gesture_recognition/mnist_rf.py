"""
Scikit-learn Random Forest and Ensemble Trainer for Sign Language MNIST.

Provides fast CPU-compatible image classification across the 24 sign language
alphabet classes with serialized joblib bundle persistence.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

from backend.data_collection.mnist_dataset import (
    DENSE_CLASSES,
    load_mnist_numpy_arrays,
    get_mnist_dataset_path,
)

logger = logging.getLogger(__name__)


def train_sign_mnist_rf(
    dataset_dir: Optional[Path] = None,
    n_estimators: int = 100,
    save_path: Optional[Path] = None,
) -> Tuple[RandomForestClassifier, Dict[str, float]]:
    """
    Train a Random Forest classifier on flat 784-dimensional Sign Language MNIST pixels.

    Returns:
        Tuple of (trained_clf, metrics_dict).
    """
    base_path = dataset_dir or get_mnist_dataset_path()
    logger.info("Loading Sign Language MNIST arrays from %s...", base_path)
    X_train, y_train, X_test, y_test = load_mnist_numpy_arrays(base_path)

    logger.info("Training Random Forest with %d trees on %d samples...", n_estimators, len(X_train))
    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=20, n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred) * 100.0
    logger.info("Random Forest Test Accuracy: %.2f%%", test_acc)

    target_path = Path(save_path or "models/gesture/sign_language_mnist_rf.joblib")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": clf,
        "classes": DENSE_CLASSES,
        "test_acc": test_acc,
        "feature_dim": 784,
    }, str(target_path))
    logger.info("Saved Random Forest model to: %s", target_path)

    return clf, {"test_accuracy": test_acc}
