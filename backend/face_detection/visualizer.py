"""
Aesthetic Face Mesh and Non-Manual Marker Visualizer for Samvaad.

Renders facial contours, eyebrow lines, lip boundaries, and real-time non-manual
marker state indicators.
"""

from typing import List, Tuple
import cv2
import numpy as np

from backend.face_detection.models import FaceData, FaceDetectionResult

# Key landmark contour loops
FACEMESH_LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 61]
FACEMESH_LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
FACEMESH_RIGHT_EYEBROW = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
FACEMESH_LEFT_EYE = [33, 160, 158, 133, 153, 144, 33]
FACEMESH_RIGHT_EYE = [362, 385, 387, 263, 373, 380, 362]


class FaceVisualizer:
    """
    Renders facial contours and non-manual marker telemetry onto image frames.
    """

    def __init__(
        self,
        color_mesh: Tuple[int, int, int] = (160, 120, 220),  # Soft violet BGR
        color_eyebrow: Tuple[int, int, int] = (0, 220, 255),  # Cyan BGR
        color_alert: Tuple[int, int, int] = (0, 165, 255),  # Amber BGR
        alpha: float = 0.65,
    ) -> None:
        self.color_mesh = color_mesh
        self.color_eyebrow = color_eyebrow
        self.color_alert = color_alert
        self.alpha = alpha

    def draw_results(
        self,
        image: np.ndarray,
        result: FaceDetectionResult,
        draw_contours: bool = True,
        draw_badge: bool = True,
    ) -> np.ndarray:
        """
        Draw face mesh contours and non-manual cue telemetry on the image.

        Args:
            image: OpenCV BGR image frame (H, W, 3).
            result: FaceDetectionResult from FaceDetector.
            draw_contours: Whether to draw eyebrow, eye, and lip lines.
            draw_badge: Whether to render non-manual marker HUD badge.

        Returns:
            np.ndarray: Annotated image.
        """
        if not result.has_face or image is None or image.size == 0:
            return image

        h, w = image.shape[:2]
        overlay = image.copy()

        for face in result.faces:
            if draw_contours and len(face.landmarks) >= 468:
                # 1. Draw Eyebrows
                self._draw_polyline(overlay, face, FACEMESH_LEFT_EYEBROW, self.color_eyebrow, 2, w, h)
                self._draw_polyline(overlay, face, FACEMESH_RIGHT_EYEBROW, self.color_eyebrow, 2, w, h)

                # 2. Draw Eyes
                self._draw_polyline(overlay, face, FACEMESH_LEFT_EYE, self.color_mesh, 1, w, h)
                self._draw_polyline(overlay, face, FACEMESH_RIGHT_EYE, self.color_mesh, 1, w, h)

                # 3. Draw Lips
                self._draw_polyline(overlay, face, FACEMESH_LIPS_OUTER, (140, 100, 240), 1, w, h)

            if draw_badge:
                self._draw_non_manual_badge(image, face, w, h)

        # Blend contours
        if draw_contours:
            cv2.addWeighted(overlay, self.alpha, image, 1.0 - self.alpha, 0, image)

        return image

    def _draw_polyline(
        self,
        canvas: np.ndarray,
        face: FaceData,
        indices: List[int],
        color: Tuple[int, int, int],
        thickness: int,
        w: int,
        h: int,
    ) -> None:
        pts = []
        for idx in indices:
            if idx < len(face.landmarks):
                lm = face.landmarks[idx]
                px, py = lm.to_pixel(w, h)
                pts.append([px, py])
        if len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)

    def _draw_non_manual_badge(
        self,
        image: np.ndarray,
        face: FaceData,
        w: int,
        h: int,
    ) -> None:
        """Render floating non-manual cue telemetry near the face."""
        if not face.landmarks:
            return

        nose = face.landmarks[1]
        nx, ny = nose.to_pixel(w, h)
        badge_x = max(10, min(w - 200, nx + 60))
        badge_y = max(60, min(h - 80, ny - 40))

        feat = face.features

        cues = []
        if feat.eyebrows_raised:
            cues.append("Brows: RAISED")
        elif feat.eyebrows_furrowed:
            cues.append("Brows: FURROWED")

        if feat.mouth_opened:
            cues.append(f"Mouth: OPEN ({feat.mouth_open_ratio:.2f})")

        if abs(feat.head_yaw) > 12.0:
            dir_str = "RIGHT" if feat.head_yaw > 0 else "LEFT"
            cues.append(f"Head: Turn {dir_str} ({abs(feat.head_yaw):.0f} deg)")

        if cues:
            # Draw semi-transparent pill
            badge_h = 18 * len(cues) + 8
            badge_w = 175
            sub_overlay = image.copy()
            cv2.rectangle(sub_overlay, (badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h), (20, 24, 32), -1)
            cv2.addWeighted(sub_overlay, 0.75, image, 0.25, 0, image)
            cv2.rectangle(image, (badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h), (0, 200, 255), 1)

            for i, cue in enumerate(cues):
                cv2.putText(
                    image,
                    cue,
                    (badge_x + 8, badge_y + 16 + (i * 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (0, 255, 200),
                    1,
                    cv2.LINE_AA,
                )
