"""
Bimanual Geometric Metric Extractor for Two-Handed Sign Language (Phase 18).
"""

import numpy as np
from typing import Optional
from backend.hand_detection.models import HandDetectionResult, HandData
from backend.two_handed.models import BimanualMetrics


class BimanualGeometryExtractor:
    """
    Computes inter-hand distance vectors, palm parallelism, and symmetry metrics.
    """

    @staticmethod
    def _compute_palm_normal(hand: HandData) -> np.ndarray:
        """Compute 3D normal vector to the palm plane formed by wrist, index_mcp, and pinky_mcp."""
        # Wrist = 0, Index_MCP = 5, Pinky_MCP = 17
        wrist = np.array([hand.landmarks[0].x, hand.landmarks[0].y, hand.landmarks[0].z], dtype=np.float32)
        idx_mcp = np.array([hand.landmarks[5].x, hand.landmarks[5].y, hand.landmarks[5].z], dtype=np.float32)
        pky_mcp = np.array([hand.landmarks[17].x, hand.landmarks[17].y, hand.landmarks[17].z], dtype=np.float32)

        v1 = idx_mcp - wrist
        v2 = pky_mcp - wrist
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        return normal / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

    @classmethod
    def extract_metrics(cls, hand_result: HandDetectionResult) -> Optional[BimanualMetrics]:
        """
        Extract bimanual metrics from a HandDetectionResult.
        """
        if hand_result.detected_count < 2:
            return None

        left_hand = hand_result.get_hand_by_label("Left")
        right_hand = hand_result.get_hand_by_label("Right")

        if left_hand is None or right_hand is None:
            # Fallback if handedness is unlabelled or identical
            left_hand, right_hand = hand_result.hands[0], hand_result.hands[1]

        # 1. Euclidean distances between key landmarks
        wrist_l = np.array([left_hand.wrist.x, left_hand.wrist.y, left_hand.wrist.z])
        wrist_r = np.array([right_hand.wrist.x, right_hand.wrist.y, right_hand.wrist.z])
        wrist_dist = float(np.linalg.norm(wrist_l - wrist_r))

        idx_l = np.array([left_hand.index_tip.x, left_hand.index_tip.y, left_hand.index_tip.z])
        idx_r = np.array([right_hand.index_tip.x, right_hand.index_tip.y, right_hand.index_tip.z])
        idx_dist = float(np.linalg.norm(idx_l - idx_r))

        thumb_l = np.array([left_hand.thumb_tip.x, left_hand.thumb_tip.y, left_hand.thumb_tip.z])
        thumb_r = np.array([right_hand.thumb_tip.x, right_hand.thumb_tip.y, right_hand.thumb_tip.z])
        thumb_dist = float(np.linalg.norm(thumb_l - thumb_r))

        # 2. Palm normal cosine similarity
        norm_l = cls._compute_palm_normal(left_hand)
        norm_r = cls._compute_palm_normal(right_hand)
        parallelism = float(np.dot(norm_l, norm_r))

        # 3. Symmetry estimation
        is_symmetric = bool(abs(wrist_l[1] - wrist_r[1]) < 0.15 and idx_dist < 0.20)

        return BimanualMetrics(
            inter_wrist_distance=wrist_dist,
            inter_index_tip_distance=idx_dist,
            inter_thumb_tip_distance=thumb_dist,
            palms_parallelism_score=parallelism,
            hands_symmetric=is_symmetric,
            both_hands_present=True,
        )
