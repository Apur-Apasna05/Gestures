"""
Static Sign Model Trainer and Evaluation Pipeline for Samvaad.

Trains Random Forest, MLP, or SVM classifiers on normalized hand landmark datasets,
evaluates on held-out test partitions, and persists serialized model bundles.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from backend.data_collection.exporter import load_static_dataset, split_dataset
from backend.config.vocabulary import VocabularyConfig, vocabulary_config

logger = logging.getLogger(__name__)


class StaticModelTrainer:
    """
    Manages static gesture model training, evaluation, and serialization.
    """

    def __init__(
        self,
        model_type: str = "random_forest",
        vocab_config: Optional[VocabularyConfig] = None,
        model_save_path: str = "models/gesture/static_gesture_model.joblib",
    ) -> None:
        self.model_type = model_type.lower()
        self.vocab = vocab_config or vocabulary_config
        self.model_save_path = Path(model_save_path)
        self.evaluation_report_path = self.model_save_path.parent / "evaluation_report.json"

        self.model: Optional[Any] = None
        self.label_map: Dict[str, int] = {}
        self.inv_label_map: Dict[int, str] = {}
        self.metrics: Dict[str, Any] = {}

    def _create_estimator(self) -> Any:
        """Instantiate the chosen classification estimator."""
        if self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=16,
                min_samples_split=2,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            )
        elif self.model_type == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=400,
                early_stopping=True,
                random_state=42,
            )
        elif self.model_type == "svm":
            return SVC(
                kernel="rbf",
                C=2.0,
                probability=True,
                random_state=42,
                class_weight="balanced",
            )
        else:
            raise ValueError(f"Unsupported model_type '{self.model_type}'. Choose 'random_forest', 'mlp', or 'svm'.")

    def train(
        self,
        processed_data_dir: str = "data/processed",
        test_ratio: float = 0.2,
        val_ratio: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Load dataset, perform stratified train/test split, fit classifier, and evaluate.

        Args:
            processed_data_dir: Path to data/processed containing label subfolders.
            test_ratio: Fraction reserved for independent testing.
            val_ratio: Fraction reserved for validation.

        Returns:
            Dict containing accuracy, precision, recall, f1, and confusion matrix.
        """
        logger.info("Loading processed dataset from %s...", processed_data_dir)
        X, y, label_map = load_static_dataset(processed_data_dir, vocab_config=self.vocab)

        if len(X) == 0:
            raise ValueError(
                f"No processed training samples found in {processed_data_dir}. "
                f"Please collect data first using backend/collect_data.py."
            )

        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            raise ValueError(
                f"Training requires at least 2 distinct classes. Found only {len(unique_classes)} class."
            )

        self.label_map = label_map
        self.inv_label_map = {idx: label for label, idx in label_map.items()}

        logger.info("Splitting dataset (N=%d, classes=%d)...", len(X), len(unique_classes))
        X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(
            X, y, test_ratio=test_ratio, val_ratio=val_ratio, seed=42
        )

        logger.info(
            "Partition sizes -> Train: %d, Val: %d, Test: %d",
            len(X_train),
            len(X_val),
            len(X_test),
        )

        # Instantiate and train model
        self.model = self._create_estimator()
        t_start = time.time()
        logger.info("Training %s classifier on %d samples...", self.model_type, len(X_train))
        self.model.fit(X_train, y_train)
        train_duration = time.time() - t_start
        logger.info("Model training completed in %.2f seconds.", train_duration)

        # Evaluate on test set (or validation + test)
        eval_X = X_test if len(X_test) > 0 else X_val if len(X_val) > 0 else X_train
        eval_y = y_test if len(y_test) > 0 else y_val if len(y_val) > 0 else y_train

        y_pred = self.model.predict(eval_X)
        y_prob = self.model.predict_proba(eval_X)

        # Compute Metrics
        acc = float(accuracy_score(eval_y, y_pred))
        prec_macro = float(precision_score(eval_y, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(eval_y, y_pred, average="macro", zero_division=0))
        f1_mac = float(f1_score(eval_y, y_pred, average="macro", zero_division=0))

        cm = confusion_matrix(eval_y, y_pred).tolist()

        active_class_names = [self.inv_label_map[c] for c in unique_classes if c in self.inv_label_map]

        self.metrics = {
            "model_type": self.model_type,
            "target_language": self.vocab.target_language,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_samples": int(len(X)),
            "train_samples": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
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
        logger.info("EVALUATION RESULTS (%s):", self.model_type.upper())
        logger.info("  Test Accuracy:        %.2f%%", acc * 100.0)
        logger.info("  Macro Precision:      %.2f%%", prec_macro * 100.0)
        logger.info("  Macro Recall:         %.2f%%", rec_macro * 100.0)
        logger.info("  Macro F1 Score:       %.2f%%", f1_mac * 100.0)
        logger.info("=" * 60)

        self.save_model_bundle()
        return self.metrics

    def save_model_bundle(self) -> None:
        """Persist model artifact bundle and evaluation JSON."""
        if self.model is None:
            raise RuntimeError("No trained model to save.")

        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)

        bundle = {
            "model": self.model,
            "label_map": self.label_map,
            "inv_label_map": self.inv_label_map,
            "model_type": self.model_type,
            "metrics": self.metrics,
            "feature_dim": 126,
        }

        joblib.dump(bundle, str(self.model_save_path))
        logger.info("Model bundle saved to: %s", self.model_save_path.resolve())

        with open(self.evaluation_report_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2)
        logger.info("Evaluation report saved to: %s", self.evaluation_report_path.resolve())
