"""
Temporal Sequence Buffer for Dynamic Gesture Modeling in Samvaad.

Maintains sliding-window normalized landmark sequences, computes joint displacement
velocities, and measures hand motion energy over time.
"""

import collections
import logging
from typing import Optional
import numpy as np

from backend.hand_detection.models import HandDetectionResult
from backend.preprocessing.feature_extractor import extract_multi_hand_features

logger = logging.getLogger(__name__)


class SequenceBuffer:
    """
    Sliding window buffer that stores a fixed temporal history of landmark feature vectors.
    """

    def __init__(self, capacity: int = 30, feature_dim: int = 126) -> None:
        """
        Initialize SequenceBuffer.

        Args:
            capacity: Maximum number of temporal frames (T) to hold (default 30).
            feature_dim: Dimensionality of each feature vector (default 126).
        """
        self.capacity = max(5, capacity)
        self.feature_dim = feature_dim
        self._buffer: collections.deque[np.ndarray] = collections.deque(maxlen=self.capacity)
        self._hand_presence_history: collections.deque[bool] = collections.deque(maxlen=self.capacity)

    @property
    def current_length(self) -> int:
        """Number of frames currently stored in buffer."""
        return len(self._buffer)

    @property
    def is_full(self) -> bool:
        """True if buffer has reached capacity."""
        return len(self._buffer) >= self.capacity

    @property
    def fill_percentage(self) -> float:
        """Buffer fill ratio [0.0, 1.0]."""
        return len(self._buffer) / float(self.capacity)

    @property
    def has_active_hand(self) -> bool:
        """True if hands were present in the majority of recent buffer frames."""
        if not self._hand_presence_history:
            return False
        return sum(self._hand_presence_history) >= (len(self._hand_presence_history) // 2)

    def add_features(self, features: np.ndarray, hand_present: bool = True) -> None:
        """
        Add a 1D feature vector to the buffer.

        Args:
            features: 1D array of shape (126,) or (63,).
            hand_present: Flag indicating if a hand was detected in this frame.
        """
        vec = features.flatten()
        if len(vec) != self.feature_dim:
            padded = np.zeros(self.feature_dim, dtype=np.float32)
            take_len = min(self.feature_dim, len(vec))
            padded[:take_len] = vec[:take_len]
            vec = padded

        self._buffer.append(vec.astype(np.float32))
        self._hand_presence_history.append(hand_present)

    def add_detection_result(self, result: Optional[HandDetectionResult]) -> None:
        """Extract multi-hand normalized features and append to sequence buffer."""
        has_hands = result.has_hands if result else False
        features, _ = extract_multi_hand_features(result)
        self.add_features(features, hand_present=has_hands)

    def get_sequence(self) -> np.ndarray:
        """
        Return the current sequence as a 2D numpy matrix of shape (T, feature_dim).
        If buffer is not full, zero-pads preceding frames.

        Returns:
            np.ndarray: Array of shape (capacity, feature_dim).
        """
        if not self._buffer:
            return np.zeros((self.capacity, self.feature_dim), dtype=np.float32)

        curr_arr = np.array(self._buffer, dtype=np.float32)
        n_frames = len(curr_arr)

        if n_frames < self.capacity:
            # Pad at the beginning so latest frames are at the end
            padded = np.zeros((self.capacity, self.feature_dim), dtype=np.float32)
            padded[self.capacity - n_frames :] = curr_arr
            return padded

        return curr_arr

    def compute_motion_energy(self) -> float:
        """
        Calculate the average landmark displacement velocity across consecutive frames.

        Returns:
            float: Average Euclidean joint displacement per frame.
        """
        if len(self._buffer) < 2:
            return 0.0

        arr = np.array(self._buffer, dtype=np.float32)
        # Compute difference between consecutive time steps
        deltas = np.diff(arr, axis=0)  # Shape (T-1, feature_dim)
        # Compute Euclidean norm of displacement for each step
        step_norms = np.linalg.norm(deltas, axis=1)
        return float(np.mean(step_norms))

    def reset(self) -> None:
        """Clear all stored sequence history."""
        self._buffer.clear()
        self._hand_presence_history.clear()
