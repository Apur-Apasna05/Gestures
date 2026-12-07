"""
Samvaad (SignBridge) — Dynamic Gesture Model Training Script.

Trains a PyTorch recurrent network (GRU or LSTM) on recorded temporal sequences.
Usage:
    python backend/train_dynamic_model.py --architecture gru --epochs 40
    python backend/train_dynamic_model.py --architecture lstm --epochs 50
"""

import argparse
import sys
from backend.config.logging_config import setup_logging
from backend.dynamic_gesture.trainer import DynamicModelTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Samvaad Dynamic Sequence Gesture Model Trainer")
    parser.add_argument(
        "--architecture",
        "-a",
        default="gru",
        choices=["gru", "lstm"],
        help="Recurrent network architecture (default: gru)",
    )
    parser.add_argument(
        "--epochs",
        "-e",
        type=int,
        default=40,
        help="Number of training epochs (default: 40)",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--data-dir",
        "-d",
        default="data/sequences",
        help="Directory containing dynamic sequence dataset",
    )
    parser.add_argument(
        "--output-path",
        "-o",
        default="models/dynamic_gesture/dynamic_gesture_model.pt",
        help="Path to save PyTorch model checkpoint",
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

    trainer = DynamicModelTrainer(
        architecture=args.architecture,
        model_save_path=args.output_path,
    )

    try:
        metrics = trainer.train(
            sequences_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )

        print("\n" + "=" * 60)
        print(f"DYNAMIC TRAINING SUCCESSFUL: {metrics['model_architecture'].upper()}")
        print("=" * 60)
        print(f"  Target Language:     {metrics['target_language']}")
        print(f"  Classes ({metrics['num_classes']}):         {', '.join(metrics['classes'])}")
        print(f"  Total Sequences:     {metrics['total_sequences']} (Train: {metrics['train_sequences']}, Test: {metrics['test_sequences']})")
        print(f"  Sequence Accuracy:   {metrics['accuracy'] * 100.0:.2f}%")
        print(f"  Macro Precision:     {metrics['precision_macro'] * 100.0:.2f}%")
        print(f"  Macro Recall:        {metrics['recall_macro'] * 100.0:.2f}%")
        print(f"  Macro F1 Score:      {metrics['f1_macro'] * 100.0:.2f}%")
        print(f"  Checkpoint Saved:    {trainer.model_save_path}")
        print("=" * 60 + "\n")
        return 0

    except Exception as e:
        print(f"\nDynamic Training Failed: {e}\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
