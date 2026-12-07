"""
Landmark and Feature Validation Module for Samvaad.

Provides sanitization, NaN/Inf checks, dimensional verification, and data integrity
validation for raw and normalized coordinates.
"""

import logging
from typing import Optional
import numpy as np

from backend.hand_detection.models import HandData

logger = logging.getLogger(__name__)


def validate_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Validate and sanitize a (21, 3) or (21, 2) landmark coordinate array.

    Args:
        landmarks: Numpy array containing landmark coordinates.

    Returns:
        np.ndarray: Sanitized float32 array with finite values.

    Raises:
        ValueError: If array shape is not (21, 3) or (21, 2).
    """
    if landmarks is None or not isinstance(landmarks, np.ndarray):
        raise ValueError("Landmarks must be a non-null numpy.ndarray.")

    if landmarks.ndim != 2 or landmarks.shape[0] != 21 or landmarks.shape[1] not in (2, 3):
        raise ValueError(
            f"Expected landmark array of shape (21, 3) or (21, 2), received: {landmarks.shape}"
        )

    # Replace any non-finite values (NaN, +Inf, -Inf) with 0.0
    sanitized = np.nan_to_num(landmarks, nan=0.0, posinf=0.0, neginf=0.0)
    return sanitized.astype(np.float32)


def is_valid_hand_data(hand: Optional[HandData]) -> bool:
    """
    Check if a HandData instance contains a valid set of 21 landmarks.

    Args:
        hand: HandData instance or None.

    Returns:
        bool: True if valid and complete.
    """
    if hand is None or not isinstance(hand, HandData):
        return False
    if len(hand.landmarks) != 21:
        return False
    return True


def sanitize_feature_vector(vec: np.ndarray, expected_dim: Optional[int] = None) -> np.ndarray:
    """
    Sanitize a 1D feature vector for numerical stability before ML inference.

    Args:
        vec: 1D numpy array.
        expected_dim: Optional required length.

    Returns:
        np.ndarray: Cleaned, finite float32 1D array.
    """
    if vec is None or not isinstance(vec, np.ndarray):
        dim = expected_dim if expected_dim is not None else 63
        return np.zeros(dim, dtype=np.float32)

    vec_1d = vec.flatten()
    if expected_dim is not None and vec_1d.shape[0] != expected_dim:
        logger.warning(
            "Feature vector length mismatch. Expected %d, got %d. Resizing with padding/truncation.",
            expected_dim,
            vec_1d.shape[0],
        )
        padded = np.zeros(expected_dim, dtype=np.float32)
        take_len = min(expected_dim, vec_1d.shape[0])
        padded[:take_len] = vec_1d[:take_len]
        vec_1d = padded

    sanitized = np.nan_to_num(vec_1d, nan=0.0, posinf=0.0, neginf=0.0)
    return sanitized.astype(np.float32)
