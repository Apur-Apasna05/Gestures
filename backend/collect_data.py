"""
Samvaad (SignBridge) — Dataset Collection Launcher.

Run this script to launch the interactive dataset recording studio.
Usage:
    python backend/collect_data.py
    python backend/collect_data.py --collector "MyName" --target-samples 60
"""

import argparse
import sys

from backend.config.settings import Settings
from backend.config.vocabulary import VocabularyConfig
from backend.config.logging_config import setup_logging
from backend.data_collection.app import DataCollectionApp


def parse_args():
    parser = argparse.ArgumentParser(description="Samvaad Dataset Collection Studio")
    parser.add_argument(
        "--collector",
        "-u",
        default="default_collector",
        help="Name of the person / session collecting the dataset",
    )
    parser.add_argument(
        "--target-samples",
        "-t",
        type=int,
        default=50,
        help="Target number of samples to collect per class (default: 50)",
    )
    parser.add_argument(
        "--camera-index",
        "-c",
        type=int,
        default=None,
        help="Camera device index",
    )
    parser.add_argument(
        "--language",
        "-l",
        default="ISL_Prototype",
        help="Target sign language identifier (default: ISL_Prototype)",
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

    settings = Settings()
    if args.camera_index is not None:
        settings.camera.camera_index = args.camera_index

    vocab = VocabularyConfig(
        target_language=args.language,
        samples_per_class_target=args.target_samples,
    )

    app = DataCollectionApp(
        app_settings=settings,
        vocab=vocab,
        collector_name=args.collector,
    )

    return app.run()


if __name__ == "__main__":
    sys.exit(main())
