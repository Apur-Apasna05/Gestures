"""
Coordinate Normalization Module for Samvaad.

Provides translation centering, scale normalization, and dimension invariance
for 21-point hand landmark coordinates.
"""

from typing import Optional
import numpy as np

from backend.config.settings import PreprocessingSettings
from backend.hand_detection.models import HandData, HandLandmarkIndex
from backend.preprocessing.validator import validate_landmarks

DEFAULT_SETTINGS = PreprocessingSettings()


def normalize_coordinates(
    landmarks: np.ndarray,
    center_wrist: bool = True,
    scale_norm: bool = True,
    include_z: bool = True,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """
    Perform translation centering and scale normalization on 21 landmark coordinates.

    Args:
        landmarks: Numpy array of shape (21, 3) or (21, 2).
        center_wrist: If True, translate all coordinates so that the wrist (index 0) is (0, 0, 0).
        scale_norm: If True, scale coordinates by the maximum distance from wrist to any landmark.
        include_z: If True, keep depth (z) coordinate; if False, return (21, 2).
        epsilon: Minimum scale factor to prevent division by zero.

    Returns:
        np.ndarray: Normalized landmark array of shape (21, 3) or (21, 2).
    """
    coords = validate_landmarks(landmarks).copy()

    # If 2D input was provided and include_z is requested, pad with 0.0 for z
    if coords.shape[1] == 2 and include_z:
        coords = np.pad(coords, ((0, 0), (0, 1)), mode="constant", constant_values=0.0)
    elif coords.shape[1] == 3 and not include_z:
        coords = coords[:, :2]

    # 1. Translation Normalization (Anchor = Wrist at index 0)
    if center_wrist:
        wrist_anchor = coords[HandLandmarkIndex.WRIST].copy()
        coords = coords - wrist_anchor

    # 2. Scale Normalization (Max Euclidean distance from wrist)
    if scale_norm:
        # Compute Euclidean distance for each landmark from the wrist (which is now at origin if centered)
        distances = np.linalg.norm(coords, axis=1)
        max_dist = float(np.max(distances))

        if max_dist < epsilon:
            scale = 1.0
        else:
            scale = max_dist

        coords = coords / scale

    return coords.astype(np.float32)


def normalize_hand(
    hand: HandData,
    config: Optional[PreprocessingSettings] = None,
) -> np.ndarray:
    """
    Normalize a HandData instance into a normalized numpy array.

    Args:
        hand: HandData instance containing 21 landmarks.
        config: Optional PreprocessingSettings.

    Returns:
        np.ndarray: Normalized coordinate array of shape (21, 3) or (21, 2).
    """
    cfg = config or DEFAULT_SETTINGS
    raw_coords = hand.to_numpy()
    return normalize_coordinates(
        landmarks=raw_coords,
        center_wrist=cfg.normalize_translation,
        scale_norm=cfg.normalize_scale,
        include_z=cfg.include_z_axis,
        epsilon=cfg.scale_epsilon,
    )


def normalize_sequence(
    sequence_coords: np.ndarray,
    config: Optional[PreprocessingSettings] = None,
) -> np.ndarray:
    """
    Normalize a temporal sequence of landmark frames.

    Args:
        sequence_coords: Array of shape (T, 21, 3) or (T, 21, 2), where T is number of frames.
        config: Optional PreprocessingSettings.

    Returns:
        np.ndarray: Normalized sequence array of shape (T, 21, 3) or (T, 21, 2).
    """
    cfg = config or DEFAULT_SETTINGS
    if sequence_coords.ndim != 3 or sequence_coords.shape[1] != 21:
        raise ValueError(
            f"Expected sequence array of shape (T, 21, 3) or (T, 21, 2), got: {sequence_coords.shape}"
        )

    t_frames = sequence_coords.shape[0]
    out_dim = 3 if cfg.include_z_axis else 2
    normalized_seq = np.zeros((t_frames, 21, out_dim), dtype=np.float32)

    for t in range(t_frames):
        normalized_seq[t] = normalize_coordinates(
            landmarks=sequence_coords[t],
            center_wrist=cfg.normalize_translation,
            scale_norm=cfg.normalize_scale,
            include_z=cfg.include_z_axis,
            epsilon=cfg.scale_epsilon,
        )

    return normalized_seq
