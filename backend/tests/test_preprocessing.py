"""
Unit and Integration Tests for Samvaad Landmark Preprocessing Module (Phase 3).
"""

import numpy as np
import pytest

from backend.config.settings import PreprocessingSettings
from backend.hand_detection.models import LandmarkPoint, HandData, HandDetectionResult
from backend.preprocessing.validator import (
    validate_landmarks,
    is_valid_hand_data,
    sanitize_feature_vector,
)
from backend.preprocessing.normalizer import (
    normalize_coordinates,
    normalize_hand,
    normalize_sequence,
)
from backend.preprocessing.feature_extractor import (
    extract_single_hand_features,
    extract_multi_hand_features,
    extract_sequence_features,
    FeaturePipeline,
)


def create_mock_hand_array(origin_x: float = 0.5, origin_y: float = 0.5, scale: float = 0.2) -> np.ndarray:
    """
    Generate synthetic 21-landmark array resembling a realistic hand shape.
    """
    # Base relative offsets for 21 joints relative to wrist (0, 0)
    base_offsets = np.array([
        [0.0, 0.0, 0.0],       # 0: Wrist
        [-0.2, -0.2, -0.05],   # 1: Thumb CMC
        [-0.3, -0.4, -0.08],   # 2: Thumb MCP
        [-0.4, -0.55, -0.10],  # 3: Thumb IP
        [-0.5, -0.7, -0.12],   # 4: Thumb Tip
        [-0.15, -0.6, -0.02],  # 5: Index MCP
        [-0.18, -0.8, -0.04],  # 6: Index PIP
        [-0.20, -0.95, -0.06], # 7: Index DIP
        [-0.22, -1.1, -0.08],  # 8: Index Tip
        [0.0, -0.65, -0.01],   # 9: Middle MCP
        [0.0, -0.88, -0.03],   # 10: Middle PIP
        [0.0, -1.05, -0.05],   # 11: Middle DIP
        [0.0, -1.2, -0.07],    # 12: Middle Tip
        [0.15, -0.6, -0.02],   # 13: Ring MCP
        [0.18, -0.8, -0.04],   # 14: Ring PIP
        [0.20, -0.95, -0.06],  # 15: Ring DIP
        [0.22, -1.1, -0.08],   # 16: Ring Tip
        [0.3, -0.5, -0.03],    # 17: Pinky MCP
        [0.35, -0.68, -0.05],  # 18: Pinky PIP
        [0.38, -0.82, -0.07],  # 19: Pinky DIP
        [0.4, -0.95, -0.09],   # 20: Pinky Tip
    ], dtype=np.float32)

    return (base_offsets * scale) + np.array([origin_x, origin_y, 0.0], dtype=np.float32)


def create_mock_hand_data(handedness: str = "Right", origin_x: float = 0.5, origin_y: float = 0.5, scale: float = 0.2) -> HandData:
    """Generate HandData instance from synthetic landmarks."""
    coords = create_mock_hand_array(origin_x=origin_x, origin_y=origin_y, scale=scale)
    landmarks = [LandmarkPoint(x=float(c[0]), y=float(c[1]), z=float(c[2])) for c in coords]
    return HandData(handedness=handedness, confidence=0.98, landmarks=landmarks)


class TestLandmarkValidator:
    """Test validation and sanitization functions."""

    def test_valid_landmark_array(self):
        arr = np.zeros((21, 3), dtype=np.float32)
        validated = validate_landmarks(arr)
        assert validated.shape == (21, 3)
        assert validated.dtype == np.float32

    def test_invalid_shape_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_landmarks(np.zeros((20, 3)))
        with pytest.raises(ValueError):
            validate_landmarks(np.zeros((21, 4)))
        with pytest.raises(ValueError):
            validate_landmarks(None)

    def test_nan_and_inf_sanitization(self):
        arr = np.ones((21, 3), dtype=np.float32)
        arr[0, 0] = np.nan
        arr[5, 1] = np.inf
        arr[10, 2] = -np.inf

        validated = validate_landmarks(arr)
        assert not np.isnan(validated).any()
        assert not np.isinf(validated).any()
        assert validated[0, 0] == 0.0
        assert validated[5, 1] == 0.0
        assert validated[10, 2] == 0.0

    def test_is_valid_hand_data(self):
        assert is_valid_hand_data(None) is False
        assert is_valid_hand_data("invalid_type") is False

        hand_valid = create_mock_hand_data()
        assert is_valid_hand_data(hand_valid) is True

        hand_invalid = HandData(handedness="Right", confidence=0.9, landmarks=[])
        assert is_valid_hand_data(hand_invalid) is False

    def test_sanitize_feature_vector(self):
        vec = np.array([1.0, np.nan, np.inf, 4.0], dtype=np.float32)
        cleaned = sanitize_feature_vector(vec, expected_dim=4)
        assert np.array_equal(cleaned, np.array([1.0, 0.0, 0.0, 4.0], dtype=np.float32))

        # Test padding
        padded = sanitize_feature_vector(np.array([1.0, 2.0]), expected_dim=5)
        assert padded.shape == (5,)
        assert np.array_equal(padded[:2], [1.0, 2.0])
        assert np.array_equal(padded[2:], [0.0, 0.0, 0.0])


class TestLandmarkNormalizer:
    """Test translation invariance, scale invariance, and normalization properties."""

    def test_wrist_anchoring_property(self):
        """Wrist (index 0) must be anchored strictly at (0, 0, 0) after normalization."""
        raw = create_mock_hand_array(origin_x=0.6, origin_y=0.4)
        normalized = normalize_coordinates(raw, center_wrist=True, scale_norm=True)
        assert np.allclose(normalized[0], [0.0, 0.0, 0.0], atol=1e-6)

    def test_translation_invariance(self):
        """Moving hand to different screen coordinates must produce identical normalized outputs."""
        hand_center = create_mock_hand_array(origin_x=0.5, origin_y=0.5)
        hand_top_left = create_mock_hand_array(origin_x=0.1, origin_y=0.15)
        hand_bottom_right = create_mock_hand_array(origin_x=0.85, origin_y=0.9)

        norm_center = normalize_coordinates(hand_center)
        norm_tl = normalize_coordinates(hand_top_left)
        norm_br = normalize_coordinates(hand_bottom_right)

        assert np.allclose(norm_center, norm_tl, atol=1e-5)
        assert np.allclose(norm_center, norm_br, atol=1e-5)

    def test_scale_invariance(self):
        """Scaling the hand (user close vs far from camera) must produce identical normalized outputs."""
        hand_normal = create_mock_hand_array(scale=0.2)
        hand_large = create_mock_hand_array(scale=0.6)  # 3x closer
        hand_small = create_mock_hand_array(scale=0.08) # 2.5x further

        norm_normal = normalize_coordinates(hand_normal)
        norm_large = normalize_coordinates(hand_large)
        norm_small = normalize_coordinates(hand_small)

        assert np.allclose(norm_normal, norm_large, atol=1e-5)
        assert np.allclose(norm_normal, norm_small, atol=1e-5)

    def test_bounded_coordinates(self):
        """Maximum distance from origin of any normalized landmark must be <= 1.0."""
        hand = create_mock_hand_array()
        normalized = normalize_coordinates(hand)
        distances = np.linalg.norm(normalized, axis=1)
        assert float(np.max(distances)) <= 1.0 + 1e-6

    def test_normalize_hand_helper(self):
        hand = create_mock_hand_data(handedness="Right")
        norm = normalize_hand(hand)
        assert norm.shape == (21, 3)
        assert norm.dtype == np.float32

    def test_normalize_sequence(self):
        t_steps = 10
        raw_seq = np.array([create_mock_hand_array(origin_x=0.3 + 0.02 * t, scale=0.15) for t in range(t_steps)])
        norm_seq = normalize_sequence(raw_seq)
        assert norm_seq.shape == (t_steps, 21, 3)
        # All frames in sequence should be invariant
        for t in range(1, t_steps):
            assert np.allclose(norm_seq[0], norm_seq[t], atol=1e-5)


class TestFeatureExtractor:
    """Test feature vectorization for single-hand, multi-hand, and sequence models."""

    def test_extract_single_hand_features_shape(self):
        hand = create_mock_hand_data()
        feats_3d = extract_single_hand_features(hand, PreprocessingSettings(include_z_axis=True))
        assert feats_3d.shape == (63,)
        assert feats_3d.dtype == np.float32

        feats_2d = extract_single_hand_features(hand, PreprocessingSettings(include_z_axis=False))
        assert feats_2d.shape == (42,)

    def test_extract_single_hand_none_returns_zeros(self):
        feats = extract_single_hand_features(None)
        assert feats.shape == (63,)
        assert np.all(feats == 0.0)

    def test_extract_multi_hand_features_both_hands(self):
        left_hand = create_mock_hand_data(handedness="Left", origin_x=0.3)
        right_hand = create_mock_hand_data(handedness="Right", origin_x=0.7)
        res = HandDetectionResult(hands=[left_hand, right_hand])

        features, mask = extract_multi_hand_features(res)
        assert features.shape == (126,)
        assert np.array_equal(mask, [1.0, 1.0])
        # Both halves must contain non-zero data
        assert not np.all(features[:63] == 0.0)
        assert not np.all(features[63:] == 0.0)

    def test_extract_multi_hand_features_single_hand(self):
        right_hand = create_mock_hand_data(handedness="Right", origin_x=0.7)
        res = HandDetectionResult(hands=[right_hand])

        features, mask = extract_multi_hand_features(res)
        assert features.shape == (126,)
        assert np.array_equal(mask, [0.0, 1.0])
        # Left half must be zeros, Right half populated
        assert np.all(features[:63] == 0.0)
        assert not np.all(features[63:] == 0.0)

    def test_extract_sequence_features(self):
        hand1 = create_mock_hand_data(handedness="Right")
        res1 = HandDetectionResult(hands=[hand1])
        res2 = HandDetectionResult(hands=[hand1])
        res3 = HandDetectionResult(hands=[])

        seq = [res1, res2, res3]
        mat = extract_sequence_features(seq, mode="multi")
        assert mat.shape == (3, 126)
        assert mat.dtype == np.float32

    def test_feature_pipeline_class(self):
        pipeline = FeaturePipeline()
        hand = create_mock_hand_data()
        res = HandDetectionResult(hands=[hand])

        vec_single = pipeline.process_hand(hand)
        assert vec_single.shape == (63,)

        vec_multi, mask = pipeline.process_detection_result(res)
        assert vec_multi.shape == (126,)

        seq_mat = pipeline.process_sequence([res, res])
        assert seq_mat.shape == (2, 126)
