"""
Samvaad (SignBridge) — Static Gesture Model Training Script.

Trains a static sign classifier (Random Forest, MLP, or SVM) on recorded dataset samples.
Usage:
    python backend/train_static_model.py --model-type random_forest
    python backend/train_static_model.py --model-type mlp --test-ratio 0.2
"""

import argparse
import sys
from backend.config.logging_config import setup_logging
from backend.gesture_recognition.trainer import StaticModelTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Samvaad Static Gesture Model Trainer")
    parser.add_argument(
        "--model-type",
        "-m",
        default="random_forest",
        choices=["random_forest", "mlp", "svm"],
        help="Classifier architecture (default: random_forest)",
    )
    parser.add_argument(
        "--data-dir",
        "-d",
        default="data/processed",
        help="Path to processed training samples directory",
    )
    parser.add_argument(
        "--test-ratio",
        "-t",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for testing (default: 0.2)",
    )
    parser.add_argument(
        "--val-ratio",
        "-v",
        type=float,
        default=0.1,
        help="Fraction of dataset reserved for validation (default: 0.1)",
    )
    parser.add_argument(
        "--output-path",
        "-o",
        default="models/gesture/static_gesture_model.joblib",
        help="Path to save serialized model bundle",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level)

    trainer = StaticModelTrainer(
        model_type=args.model_type,
        model_save_path=args.output_path,
    )

    try:
        metrics = trainer.train(
            processed_data_dir=args.data_dir,
            test_ratio=args.test_ratio,
            val_ratio=args.val_ratio,
        )

        print("\n" + "=" * 60)
        print(f"TRAINING SUCCESSFUL: {metrics['model_type'].upper()}")
        print("=" * 60)
        print(f"  Target Language:     {metrics['target_language']}")
        print(f"  Classes ({metrics['num_classes']}):         {', '.join(metrics['classes'])}")
        print(f"  Total Samples:       {metrics['total_samples']} (Train: {metrics['train_samples']}, Test: {metrics['test_samples']})")
        print(f"  Test Accuracy:       {metrics['accuracy'] * 100.0:.2f}%")
        print(f"  Macro Precision:     {metrics['precision_macro'] * 100.0:.2f}%")
        print(f"  Macro Recall:        {metrics['recall_macro'] * 100.0:.2f}%")
        print(f"  Macro F1 Score:      {metrics['f1_macro'] * 100.0:.2f}%")
        print(f"  Model Saved To:      {trainer.model_save_path}")
        print("=" * 60 + "\n")
        return 0

    except Exception as e:
        print(f"\nTraining Failed: {e}\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
