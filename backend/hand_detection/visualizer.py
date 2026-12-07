"""
Hand Landmark Visualization and Skeleton Rendering for Samvaad.

Renders 21 hand landmarks, bones, and handedness badges with high aesthetic quality.
"""

from typing import Tuple
import cv2
import numpy as np

from backend.hand_detection.models import (
    HandData,
    HandDetectionResult,
    HAND_CONNECTIONS,
    HandLandmarkIndex,
)


class HandVisualizer:
    """Renders hand landmarks, connections, and metadata badges onto video frames."""

    # High-contrast color palettes (BGR format)
    # Right Hand: Vivid Cyan / Azure
    COLOR_RIGHT_BONE: Tuple[int, int, int] = (255, 180, 0)
    COLOR_RIGHT_JOINT: Tuple[int, int, int] = (255, 230, 100)
    COLOR_RIGHT_TIP: Tuple[int, int, int] = (255, 255, 255)

    # Left Hand: Vivid Warm Coral / Amber
    COLOR_LEFT_BONE: Tuple[int, int, int] = (50, 120, 255)
    COLOR_LEFT_JOINT: Tuple[int, int, int] = (100, 180, 255)
    COLOR_LEFT_TIP: Tuple[int, int, int] = (255, 255, 255)

    # Unknown Hand: Lime Green
    COLOR_DEFAULT_BONE: Tuple[int, int, int] = (0, 255, 128)
    COLOR_DEFAULT_JOINT: Tuple[int, int, int] = (100, 255, 180)

    TIP_INDICES = {
        HandLandmarkIndex.THUMB_TIP,
        HandLandmarkIndex.INDEX_FINGER_TIP,
        HandLandmarkIndex.MIDDLE_FINGER_TIP,
        HandLandmarkIndex.RING_FINGER_TIP,
        HandLandmarkIndex.PINKY_TIP,
    }

    def __init__(
        self,
        bone_thickness: int = 2,
        joint_radius: int = 4,
        tip_radius: int = 6,
        show_handedness: bool = True,
    ) -> None:
        self.bone_thickness = bone_thickness
        self.joint_radius = joint_radius
        self.tip_radius = tip_radius
        self.show_handedness = show_handedness

    def _get_colors(self, handedness: str) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
        """Return (bone_color, joint_color, tip_color) based on handedness."""
        if handedness.lower() == "right":
            return self.COLOR_RIGHT_BONE, self.COLOR_RIGHT_JOINT, self.COLOR_RIGHT_TIP
        elif handedness.lower() == "left":
            return self.COLOR_LEFT_BONE, self.COLOR_LEFT_JOINT, self.COLOR_LEFT_TIP
        return self.COLOR_DEFAULT_BONE, self.COLOR_DEFAULT_JOINT, (255, 255, 255)

    def draw_hand(self, frame: np.ndarray, hand: HandData) -> np.ndarray:
        """
        Draw a single hand's landmarks, skeletal connections, and handedness badge.

        Args:
            frame: Target BGR image frame.
            hand: HandData object containing 21 landmarks.

        Returns:
            np.ndarray: Annotated frame.
        """
        h, w = frame.shape[:2]
        bone_color, joint_color, tip_color = self._get_colors(hand.handedness)

        # Convert all landmarks to pixel coordinates
        pixel_points = [lm.to_pixel(w, h) for lm in hand.landmarks]

        # 1. Draw skeletal bones
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(pixel_points) and end_idx < len(pixel_points):
                pt1 = pixel_points[start_idx]
                pt2 = pixel_points[end_idx]
                cv2.line(frame, pt1, pt2, bone_color, self.bone_thickness, cv2.LINE_AA)

        # 2. Draw joint landmarks
        for idx, (px, py) in enumerate(pixel_points):
            if idx in self.TIP_INDICES:
                # Highlighted fingertip
                cv2.circle(frame, (px, py), self.tip_radius + 2, bone_color, -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), self.tip_radius, tip_color, -1, cv2.LINE_AA)
            else:
                # Standard joint
                cv2.circle(frame, (px, py), self.joint_radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), self.joint_radius, joint_color, -1, cv2.LINE_AA)

        # 3. Draw Handedness Badge near wrist
        if self.show_handedness and len(pixel_points) > 0:
            wrist_px, wrist_py = pixel_points[HandLandmarkIndex.WRIST]
            badge_text = f"{hand.handedness} ({int(hand.confidence * 100)}%)"

            # Position slightly below or above wrist
            bx = max(10, min(wrist_px - 40, w - 120))
            by = min(h - 15, wrist_py + 28)

            # Badge background
            cv2.rectangle(frame, (bx - 4, by - 16), (bx + 110, by + 4), (20, 24, 30), -1)
            cv2.rectangle(frame, (bx - 4, by - 16), (bx + 110, by + 4), bone_color, 1)
            cv2.putText(
                frame,
                badge_text,
                (bx, by - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return frame

    def draw_results(self, frame: np.ndarray, result: HandDetectionResult) -> np.ndarray:
        """
        Draw all detected hands from a HandDetectionResult.

        Args:
            frame: Target BGR frame.
            result: HandDetectionResult containing zero or more detected hands.

        Returns:
            np.ndarray: Frame with all hands drawn.
        """
        for hand in result.hands:
            self.draw_hand(frame, hand)
        return frame
