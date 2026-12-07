"""
Hand Landmark Data Models for Samvaad.

Defines strongly-typed data structures for hand landmarks, handedness,
and multi-hand detection results.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional
import numpy as np


class HandLandmarkIndex(IntEnum):
    """MediaPipe 21 Hand Landmark Indices."""
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# Standard skeletal connection pairs (start_index, end_index)
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring finger
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm base cross-links
    (5, 9), (9, 13), (13, 17),
]


@dataclass
class LandmarkPoint:
    """A single 3D landmark point in normalized coordinates."""
    x: float
    y: float
    z: float = 0.0
    visibility: Optional[float] = None

    def to_tuple(self) -> tuple[float, float, float]:
        """Return (x, y, z) tuple."""
        return (self.x, self.y, self.z)

    def to_pixel(self, image_width: int, image_height: int) -> tuple[int, int]:
        """Convert normalized [0, 1] coordinates to integer pixel coordinates."""
        px = int(np.clip(self.x * image_width, 0, image_width - 1))
        py = int(np.clip(self.y * image_height, 0, image_height - 1))
        return px, py


@dataclass
class HandData:
    """Represents a single detected hand with 21 landmarks and handedness."""
    handedness: str  # "Left", "Right", or "Unknown"
    confidence: float
    landmarks: List[LandmarkPoint] = field(default_factory=list)

    @property
    def wrist(self) -> LandmarkPoint:
        return self.landmarks[HandLandmarkIndex.WRIST]

    @property
    def thumb_tip(self) -> LandmarkPoint:
        return self.landmarks[HandLandmarkIndex.THUMB_TIP]

    @property
    def index_tip(self) -> LandmarkPoint:
        return self.landmarks[HandLandmarkIndex.INDEX_FINGER_TIP]

    @property
    def middle_tip(self) -> LandmarkPoint:
        return self.landmarks[HandLandmarkIndex.MIDDLE_FINGER_TIP]

    @property
    def ring_tip(self) -> LandmarkPoint:
        return self.landmarks[HandLandmarkIndex.RING_FINGER_TIP]

    @property
    def pinky_tip(self) -> LandmarkPoint:
        return self.landmarks[HandLandmarkIndex.PINKY_TIP]

    def to_numpy(self) -> np.ndarray:
        """
        Convert the 21 landmarks into a numpy array of shape (21, 3).
        Each row is [x, y, z].
        """
        return np.array([[lm.x, lm.y, lm.z] for lm in self.landmarks], dtype=np.float32)

    def to_dict(self) -> dict:
        """Convert hand data into a serializable dictionary."""
        return {
            "handedness": self.handedness,
            "confidence": round(self.confidence, 4),
            "landmarks": [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in self.landmarks],
        }


@dataclass
class HandDetectionResult:
    """Encapsulates the complete detection output for a single frame."""
    hands: List[HandData] = field(default_factory=list)
    inference_time_ms: float = 0.0
    timestamp: float = 0.0

    @property
    def detected_count(self) -> int:
        """Number of detected hands."""
        return len(self.hands)

    @property
    def has_hands(self) -> bool:
        """True if at least one hand was detected."""
        return len(self.hands) > 0

    def get_hand_by_label(self, label: str) -> Optional[HandData]:
        """Find the first hand matching 'Left' or 'Right'."""
        for hand in self.hands:
            if hand.handedness.lower() == label.lower():
                return hand
        return None
