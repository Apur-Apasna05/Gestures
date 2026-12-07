"""
Face Landmark and Non-Manual Marker Data Models for Samvaad.

Represents 478 3D facial landmarks, geometric regions, and non-manual linguistic cues
(eyebrow raises, mouth opening, head pose).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class FaceLandmarkPoint:
    """A single normalized 3D facial landmark coordinate."""

    x: float
    y: float
    z: float
    visibility: float = 1.0

    def to_pixel(self, image_width: int, image_height: int) -> Tuple[int, int]:
        """Convert normalized coordinates [0.0, 1.0] to pixel coordinates."""
        px = int(np.clip(self.x * image_width, 0, image_width - 1))
        py = int(np.clip(self.y * image_height, 0, image_height - 1))
        return px, py

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float32)


@dataclass
class NonManualFeatures:
    """Extracted non-manual sign language facial and head orientation markers."""

    left_eyebrow_elevation: float = 0.0  # Relative elevation of left eyebrow
    right_eyebrow_elevation: float = 0.0  # Relative elevation of right eyebrow
    eyebrows_raised: bool = False  # True when eyebrows elevated (questions/emphasis)
    eyebrows_furrowed: bool = False  # True when eyebrows drawn together (wh-questions/intense)
    mouth_open_ratio: float = 0.0  # Vertical opening relative to mouth width
    mouth_opened: bool = False  # True when mouth is distinctly open
    mouth_smile_ratio: float = 0.0  # Mouth corner curvature
    head_pitch: float = 0.0  # Head nodding up/down in degrees
    head_yaw: float = 0.0  # Head turning left/right in degrees
    head_roll: float = 0.0  # Head tilting side-to-side in degrees

    def to_dict(self) -> dict:
        return {
            "left_eyebrow_elevation": round(self.left_eyebrow_elevation, 3),
            "right_eyebrow_elevation": round(self.right_eyebrow_elevation, 3),
            "eyebrows_raised": self.eyebrows_raised,
            "eyebrows_furrowed": self.eyebrows_furrowed,
            "mouth_open_ratio": round(self.mouth_open_ratio, 3),
            "mouth_opened": self.mouth_opened,
            "mouth_smile_ratio": round(self.mouth_smile_ratio, 3),
            "head_pitch": round(self.head_pitch, 1),
            "head_yaw": round(self.head_yaw, 1),
            "head_roll": round(self.head_roll, 1),
        }


@dataclass
class FaceData:
    """Data container for a detected face with 478 3D landmarks and non-manual features."""

    landmarks: List[FaceLandmarkPoint]
    confidence: float = 1.0
    features: NonManualFeatures = field(default_factory=NonManualFeatures)

    @property
    def landmark_count(self) -> int:
        return len(self.landmarks)

    def to_numpy(self) -> np.ndarray:
        """Convert landmarks to (N, 3) float32 numpy array."""
        return np.array([[lm.x, lm.y, lm.z] for lm in self.landmarks], dtype=np.float32)

    def to_dict(self) -> dict:
        return {
            "confidence": round(self.confidence, 4),
            "landmark_count": len(self.landmarks),
            "features": self.features.to_dict(),
            "landmarks": [[round(lm.x, 4), round(lm.y, 4), round(lm.z, 4)] for lm in self.landmarks],
        }


@dataclass
class FaceDetectionResult:
    """Encapsulates the complete result of face detection on a single frame."""

    faces: List[FaceData] = field(default_factory=list)
    inference_time_ms: float = 0.0

    @property
    def detected_count(self) -> int:
        return len(self.faces)

    @property
    def has_face(self) -> bool:
        return len(self.faces) > 0

    @property
    def primary_face(self) -> Optional[FaceData]:
        """Return the primary (highest confidence or first) face."""
        return self.faces[0] if self.faces else None

    def to_dict(self) -> dict:
        return {
            "detected_count": self.detected_count,
            "has_face": self.has_face,
            "inference_time_ms": round(self.inference_time_ms, 2),
            "faces": [f.to_dict() for f in self.faces],
        }
