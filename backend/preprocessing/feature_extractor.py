"""
Feature Extraction and Serialization Pipeline for Samvaad.

Converts raw HandDetectionResult instances into standardized, flattened, and
validated feature vectors for ML classifiers.
"""

from typing import List, Optional, Tuple
import numpy as np

from backend.config.settings import PreprocessingSettings
from backend.hand_detection.models import HandData, HandDetectionResult
from backend.preprocessing.normalizer import normalize_hand, normalize_coordinates
from backend.preprocessing.validator import is_valid_hand_data, sanitize_feature_vector

DEFAULT_SETTINGS = PreprocessingSettings()


def extract_single_hand_features(
    hand: Optional[HandData],
    config: Optional[PreprocessingSettings] = None,
) -> np.ndarray:
    """
    Extract a normalized, flattened 1D feature vector for a single hand.

    Args:
        hand: HandData instance or None.
        config: Optional PreprocessingSettings.

    Returns:
        np.ndarray: 1D float32 array of shape (63,) (or (42,) if 2D).
    """
    cfg = config or DEFAULT_SETTINGS
    dim = 63 if cfg.include_z_axis else 42

    if not is_valid_hand_data(hand):
        return np.zeros(dim, dtype=np.float32)

    normalized_coords = normalize_hand(hand, config=cfg)
    flattened = normalized_coords.flatten()
    return sanitize_feature_vector(flattened, expected_dim=dim)


def extract_multi_hand_features(
    result: Optional[HandDetectionResult],
    config: Optional[PreprocessingSettings] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract a canonical two-hand feature vector (Left Hand + Right Hand).

    Canonical layout:
    - Index [0:63]   : Left Hand normalized landmarks (zeros if not detected)
    - Index [63:126] : Right Hand normalized landmarks (zeros if not detected)

    Args:
        result: HandDetectionResult instance or None.
        config: Optional PreprocessingSettings.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - features: 1D array of shape (126,) (or (84,) if 2D).
            - presence_mask: 1D array of shape (2,) indicating [left_present, right_present].
    """
    cfg = config or DEFAULT_SETTINGS
    single_dim = 63 if cfg.include_z_axis else 42
    total_dim = single_dim * 2

    features = np.zeros(total_dim, dtype=np.float32)
    presence_mask = np.zeros(2, dtype=np.float32)  # [Left, Right]

    if result is None or not result.has_hands:
        return features, presence_mask

    # Separate Left and Right hands
    left_hand = result.get_hand_by_label("Left")
    right_hand = result.get_hand_by_label("Right")

    # If only 1 hand was detected and its label is Unknown, assign to Right Hand by default
    if left_hand is None and right_hand is None and len(result.hands) > 0:
        right_hand = result.hands[0]

    if is_valid_hand_data(left_hand):
        features[0:single_dim] = extract_single_hand_features(left_hand, config=cfg)
        presence_mask[0] = 1.0

    if is_valid_hand_data(right_hand):
        features[single_dim:total_dim] = extract_single_hand_features(right_hand, config=cfg)
        presence_mask[1] = 1.0

    return sanitize_feature_vector(features, expected_dim=total_dim), presence_mask


def extract_sequence_features(
    sequence: List[HandDetectionResult],
    config: Optional[PreprocessingSettings] = None,
    mode: str = "multi",
) -> np.ndarray:
    """
    Extract a 2D temporal feature matrix for a sequence of frames (for dynamic models).

    Args:
        sequence: List of HandDetectionResult objects across T frames.
        config: Optional PreprocessingSettings.
        mode: "multi" for 126-dim two-hand vectors or "single" for 63-dim dominant hand vectors.

    Returns:
        np.ndarray: 2D array of shape (T, D), where T is sequence length and D is feature dimension.
    """
    cfg = config or DEFAULT_SETTINGS
    t_steps = len(sequence)

    if mode == "single":
        feat_dim = 63 if cfg.include_z_axis else 42
        matrix = np.zeros((t_steps, feat_dim), dtype=np.float32)
        for t, res in enumerate(sequence):
            primary_hand = res.hands[0] if (res and res.has_hands) else None
            matrix[t] = extract_single_hand_features(primary_hand, config=cfg)
        return matrix
    else:
        feat_dim = 126 if cfg.include_z_axis else 84
        matrix = np.zeros((t_steps, feat_dim), dtype=np.float32)
        for t, res in enumerate(sequence):
            feats, _ = extract_multi_hand_features(res, config=cfg)
            matrix[t] = feats
        return matrix


class FeaturePipeline:
    """
    High-level, reusable feature extraction pipeline for static and dynamic ML inference.
    """

    def __init__(self, config: Optional[PreprocessingSettings] = None) -> None:
        self.config = config or DEFAULT_SETTINGS

    def process_hand(self, hand: Optional[HandData]) -> np.ndarray:
        """Process a single hand into a 63-dim feature vector."""
        return extract_single_hand_features(hand, self.config)

    def process_detection_result(self, result: Optional[HandDetectionResult]) -> Tuple[np.ndarray, np.ndarray]:
        """Process a detection result into a canonical 126-dim two-hand vector and presence mask."""
        return extract_multi_hand_features(result, self.config)

    def process_sequence(self, sequence: List[HandDetectionResult], mode: str = "multi") -> np.ndarray:
        """Process a temporal sequence buffer into a (T, D) matrix."""
        return extract_sequence_features(sequence, self.config, mode=mode)
