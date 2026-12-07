"""
Kinematic Sign Boundary and Coarticulation Detector for Samvaad (Phase 21).
"""

from collections import deque
import time
from typing import Optional
import numpy as np

from backend.hand_detection.models import HandDetectionResult, LandmarkPoint
from backend.segmentation.models import KinematicPhase, SignBoundaryEvent


class SignBoundaryDetector:
    """
    Analyzes hand movement kinematics to detect sign boundaries and transition phases in continuous signing.
    """

    def __init__(
        self,
        history_size: int = 10,
        velocity_hold_threshold: float = 0.04,
        velocity_stroke_threshold: float = 0.12,
    ) -> None:
        self.history_size = history_size
        self.hold_threshold = velocity_hold_threshold
        self.stroke_threshold = velocity_stroke_threshold
        self._positions: deque = deque(maxlen=history_size)
        self._timestamps: deque = deque(maxlen=history_size)
        self._prev_velocity = 0.0

    def reset(self) -> None:
        """Clear motion history."""
        self._positions.clear()
        self._timestamps.clear()
        self._prev_velocity = 0.0

    def update(self, hand_result: Optional[HandDetectionResult]) -> SignBoundaryEvent:
        """
        Process a single frame and detect kinematic phase and sign boundary.
        """
        now = time.time()

        if not hand_result or not hand_result.has_hands:
            self.reset()
            return SignBoundaryEvent(
                is_boundary=False,
                phase=KinematicPhase.RETRACTION,
                velocity=0.0,
                acceleration=0.0,
                confidence=0.50,
                timestamp=now,
            )

        # Track dominant wrist and index tip position
        primary_hand = hand_result.hands[0]
        pos = np.array([
            (primary_hand.wrist.x + primary_hand.index_tip.x) / 2.0,
            (primary_hand.wrist.y + primary_hand.index_tip.y) / 2.0,
            (primary_hand.wrist.z + primary_hand.index_tip.z) / 2.0,
        ], dtype=np.float32)

        self._positions.append(pos)
        self._timestamps.append(now)

        if len(self._positions) < 3:
            return SignBoundaryEvent(
                is_boundary=False,
                phase=KinematicPhase.PREPARATION,
                velocity=0.0,
                acceleration=0.0,
                confidence=0.60,
                timestamp=now,
            )

        # Compute instantaneous velocity (displacement per sec)
        dt = max(1e-3, self._timestamps[-1] - self._timestamps[-2])
        dp = np.linalg.norm(self._positions[-1] - self._positions[-2])
        velocity = float(dp / dt)

        # Compute acceleration
        dv = velocity - self._prev_velocity
        acceleration = float(dv / dt)
        self._prev_velocity = velocity

        # Determine Kinematic Phase and Boundary Trigger
        is_boundary = False
        if velocity < self.hold_threshold:
            phase = KinematicPhase.HOLD
            # A hold preceded by a high stroke velocity indicates target sign completion (boundary)
            if any(p > self.stroke_threshold for p in [self._prev_velocity]):
                is_boundary = True
        elif velocity > self.stroke_threshold:
            phase = KinematicPhase.STROKE
        else:
            phase = KinematicPhase.COARTICULATION

        return SignBoundaryEvent(
            is_boundary=is_boundary,
            phase=phase,
            velocity=velocity,
            acceleration=acceleration,
            confidence=0.88,
            timestamp=now,
        )
