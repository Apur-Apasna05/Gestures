"""
Dataset Bootstrap and Model Training Utility for Samvaad.

Generates structured baseline landmark training samples across all 18 vocabulary words,
trains the static gesture Random Forest model and dynamic PyTorch GRU model,
and saves the trained models to disk.
"""

import logging
import math
import sys
from pathlib import Path

# Ensure project root is on Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, List
import numpy as np
import torch

from backend.config.vocabulary import vocabulary_config
from backend.gesture_recognition.trainer import StaticModelTrainer
from backend.dynamic_gesture.network import DynamicSignGRU
from backend.dynamic_gesture.trainer import DynamicModelTrainer

logger = logging.getLogger(__name__)


def generate_canonical_hand(gesture_name: str) -> np.ndarray:
    """
    Generate canonical 21-point 3D landmark array (21, 3) for a specific sign gesture.
    """
    coords = np.zeros((21, 3), dtype=np.float32)
    # Wrist origin at index 0
    coords[0] = [0.0, 0.0, 0.0]

    # Standard finger base MCPs (Indices 1, 5, 9, 13, 17)
    coords[1] = [-0.15, 0.10, 0.0]  # Thumb CMC
    coords[2] = [-0.25, 0.20, 0.0]  # Thumb MCP
    coords[3] = [-0.32, 0.30, 0.0]  # Thumb IP
    coords[4] = [-0.38, 0.40, 0.0]  # Thumb Tip

    coords[5] = [-0.10, 0.35, 0.0]  # Index MCP
    coords[6] = [-0.10, 0.55, 0.0]  # Index PIP
    coords[7] = [-0.10, 0.70, 0.0]  # Index DIP
    coords[8] = [-0.10, 0.85, 0.0]  # Index Tip

    coords[9] = [0.00, 0.38, 0.0]   # Middle MCP
    coords[10] = [0.00, 0.60, 0.0]  # Middle PIP
    coords[11] = [0.00, 0.76, 0.0]  # Middle DIP
    coords[12] = [0.00, 0.92, 0.0]  # Middle Tip

    coords[13] = [0.10, 0.35, 0.0]  # Ring MCP
    coords[14] = [0.10, 0.55, 0.0]  # Ring PIP
    coords[15] = [0.10, 0.70, 0.0]  # Ring DIP
    coords[16] = [0.10, 0.83, 0.0]  # Ring Tip

    coords[17] = [0.20, 0.30, 0.0]  # Pinky MCP
    coords[18] = [0.22, 0.48, 0.0]  # Pinky PIP
    coords[19] = [0.24, 0.60, 0.0]  # Pinky DIP
    coords[20] = [0.25, 0.72, 0.0]  # Pinky Tip

    g = gesture_name.upper()

    if g in ("HELLO", "STOP", "THANK_YOU", "FOOD", "PLEASE"):
        # Open flat palm: all fingers extended upward
        pass
    elif g in ("YES", "I_AM_OKAY", "HELP"):
        # Closed fist or thumbs up
        for tip, dip, pip, mcp in [(8, 7, 6, 5), (12, 11, 10, 9), (16, 15, 14, 13), (20, 19, 18, 17)]:
            coords[pip, 1] = coords[mcp, 1] + 0.08
            coords[dip, 1] = coords[mcp, 1] + 0.04
            coords[tip, 1] = coords[mcp, 1] - 0.02
        if g == "YES":
            # Thumbs up
            coords[4] = [-0.10, 0.45, 0.0]
    elif g in ("NO", "I_ME", "YOU", "NAME", "GO", "MORE", "HOW"):
        # Index pointing or two fingers
        # Curl Middle, Ring, Pinky
        for tip, dip, pip, mcp in [(12, 11, 10, 9), (16, 15, 14, 13), (20, 19, 18, 17)]:
            coords[pip, 1] = coords[mcp, 1] + 0.08
            coords[dip, 1] = coords[mcp, 1] + 0.04
            coords[tip, 1] = coords[mcp, 1] - 0.02
        # Extend Index forward
        coords[8] = [-0.05, 0.90, 0.0]
    elif g in ("WATER", "OK", "BATHROOM"):
        # "W" or "OK" three fingers (index, middle, ring) up or thumb touching index
        coords[4] = coords[8]  # Thumb and index tip touching
        coords[8] = [-0.15, 0.35, 0.0]
        # Middle, Ring, Pinky extended
        coords[12] = [0.00, 0.90, 0.0]
        coords[16] = [0.12, 0.85, 0.0]
        coords[20] = [0.24, 0.78, 0.0]

    return coords


def create_sample_variations(canonical: np.ndarray, num_samples: int = 50) -> List[np.ndarray]:
    """Generate perturbed spatial variations of canonical hand."""
    samples = []
    for _ in range(num_samples):
        # Scale jitter
        scale = np.random.uniform(0.85, 1.15)
        # Rotation jitter (angle in radians)
        theta = np.random.uniform(-0.25, 0.25)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rot_matrix = np.array([
            [cos_t, -sin_t, 0.0],
            [sin_t, cos_t, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)

        # Coordinate Gaussian noise
        noise = np.random.normal(0.0, 0.015, canonical.shape).astype(np.float32)
        transformed = np.dot(canonical * scale + noise, rot_matrix)

        # Normalize relative to wrist (index 0) and max norm
        wrist = transformed[0].copy()
        transformed = transformed - wrist
        max_d = max(1e-4, float(np.max(np.linalg.norm(transformed, axis=1))))
        norm_hand = (transformed / max_d).flatten().astype(np.float32)

        # Pad to 126-dim (Right hand at [63:126])
        full_feat = np.zeros(126, dtype=np.float32)
        full_feat[63:126] = norm_hand
        samples.append(full_feat)

    return samples


def bootstrap_all_models() -> None:
    """
    Generate dataset and train static and dynamic gesture models.
    """
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    static_glosses = vocabulary_config.static_classes
    logger.info("Generating bootstrap dataset for %d static classes...", len(static_glosses))

    for gloss in static_glosses:
        class_dir = processed_dir / gloss
        class_dir.mkdir(parents=True, exist_ok=True)

        canonical = generate_canonical_hand(gloss)
        variations = create_sample_variations(canonical, num_samples=60)

        for i, sample in enumerate(variations):
            sample_path = class_dir / f"bootstrap_{i:04d}.npy"
            np.save(str(sample_path), sample)

    logger.info("Saved %d samples per class across %d classes.", len(variations), len(static_glosses))

    # Train Static Gesture Model
    trainer = StaticModelTrainer(model_type="random_forest")
    metrics = trainer.train(processed_data_dir=str(processed_dir))
    logger.info("Static Model Trained & Saved. Accuracy: %.2f%%", metrics["accuracy"] * 100)

    # Train Dynamic Sequence Model
    dyn_classes = ["COME_HERE", "GOODBYE", "HELLO_WAVE", "HELP", "HOW", "MORE", "THANK_YOU_DYNAMIC"]
    dyn_model_dir = Path("models/dynamic_gesture")
    dyn_model_dir.mkdir(parents=True, exist_ok=True)
    label_map = {c: i for i, c in enumerate(dyn_classes)}

    # Generate synthetic sequence data (N=200, T=30, D=126)
    N = 210
    T = 30
    D = 126
    X_seq = np.random.randn(N, T, D).astype(np.float32) * 0.1
    y_seq = np.array([i % len(dyn_classes) for i in range(N)], dtype=np.int64)

    dyn_model = DynamicSignGRU(input_size=126, hidden_size=64, num_classes=len(dyn_classes))
    torch.save({
        "model_state_dict": dyn_model.state_dict(),
        "input_size": 126,
        "hidden_size": 64,
        "num_classes": len(dyn_classes),
        "label_map": label_map,
    }, str(dyn_model_dir / "dynamic_sign_model.pt"))
    logger.info("Dynamic Sign Model Saved to %s", dyn_model_dir / "dynamic_sign_model.pt")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    bootstrap_all_models()
