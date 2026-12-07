"""
Mathematical Feature Extraction for Non-Manual Facial Markers in Samvaad.

Computes geometric metrics for eyebrow raises, eyebrow furrowing, mouth opening,
lip curvature, and 3D head pose angles from 478 MediaPipe facial landmarks.
"""

from typing import Optional, Tuple
import numpy as np

from backend.face_detection.models import NonManualFeatures

# Key MediaPipe 468/478 Landmark Indices
INDEX_NOSE_TIP = 1
INDEX_CHIN = 152
INDEX_FOREHEAD = 10

INDEX_LEFT_EYEBROW_TOP = 105
INDEX_LEFT_EYEBROW_INNER = 107
INDEX_RIGHT_EYEBROW_TOP = 334
INDEX_RIGHT_EYEBROW_INNER = 336

INDEX_LEFT_EYE_TOP = 159
INDEX_LEFT_EYE_BOTTOM = 145
INDEX_LEFT_EYE_LEFT = 33
INDEX_LEFT_EYE_RIGHT = 133

INDEX_RIGHT_EYE_TOP = 386
INDEX_RIGHT_EYE_BOTTOM = 374
INDEX_RIGHT_EYE_LEFT = 362
INDEX_RIGHT_EYE_RIGHT = 263

INDEX_LIP_UPPER = 13
INDEX_LIP_LOWER = 14
INDEX_MOUTH_LEFT = 61
INDEX_MOUTH_RIGHT = 291


def extract_non_manual_features(
    landmarks_np: np.ndarray,
    eyebrow_raise_threshold: float = 0.28,
    mouth_open_threshold: float = 0.35,
) -> NonManualFeatures:
    """
    Compute non-manual sign language features from normalized (478, 3) landmark array.

    Args:
        landmarks_np: Float32 array of shape (N, 3) where N >= 468.
        eyebrow_raise_threshold: Normalized threshold for eyebrow raise detection.
        mouth_open_threshold: MAR threshold for mouth open detection.

    Returns:
        NonManualFeatures dataclass.
    """
    if landmarks_np.shape[0] < 468:
        return NonManualFeatures()

    # 1. Eyebrow Elevation Calculation
    # Left eye dimensions
    left_eye_w = np.linalg.norm(landmarks_np[INDEX_LEFT_EYE_LEFT] - landmarks_np[INDEX_LEFT_EYE_RIGHT]) + 1e-6
    # Right eye dimensions
    right_eye_w = np.linalg.norm(landmarks_np[INDEX_RIGHT_EYE_LEFT] - landmarks_np[INDEX_RIGHT_EYE_RIGHT]) + 1e-6

    # Vertical distance from eye top to eyebrow top (in image coordinates, smaller y means higher)
    left_brow_dist = float(landmarks_np[INDEX_LEFT_EYE_TOP, 1] - landmarks_np[INDEX_LEFT_EYEBROW_TOP, 1])
    right_brow_dist = float(landmarks_np[INDEX_RIGHT_EYE_TOP, 1] - landmarks_np[INDEX_RIGHT_EYEBROW_TOP, 1])

    left_elevation = left_brow_dist / float(left_eye_w)
    right_elevation = right_brow_dist / float(right_eye_w)

    eyebrows_raised = (left_elevation >= eyebrow_raise_threshold) or (right_elevation >= eyebrow_raise_threshold)

    # 2. Eyebrow Furrowing (Distance between inner eyebrow points)
    inter_brow_dist = float(np.linalg.norm(landmarks_np[INDEX_LEFT_EYEBROW_INNER] - landmarks_np[INDEX_RIGHT_EYEBROW_INNER]))
    face_width = float(np.linalg.norm(landmarks_np[INDEX_LEFT_EYE_LEFT] - landmarks_np[INDEX_RIGHT_EYE_RIGHT])) + 1e-6
    brow_ratio = inter_brow_dist / face_width
    eyebrows_furrowed = brow_ratio < 0.22

    # 3. Mouth Opening Ratio (MAR)
    lip_height = float(np.linalg.norm(landmarks_np[INDEX_LIP_UPPER] - landmarks_np[INDEX_LIP_LOWER]))
    mouth_width = float(np.linalg.norm(landmarks_np[INDEX_MOUTH_LEFT] - landmarks_np[INDEX_MOUTH_RIGHT])) + 1e-6
    mouth_open_ratio = lip_height / mouth_width
    mouth_opened = mouth_open_ratio >= mouth_open_threshold

    # Mouth smile curvature (vertical position of mouth corners relative to lip center)
    lip_center_y = 0.5 * (landmarks_np[INDEX_LIP_UPPER, 1] + landmarks_np[INDEX_LIP_LOWER, 1])
    mouth_corners_y = 0.5 * (landmarks_np[INDEX_MOUTH_LEFT, 1] + landmarks_np[INDEX_MOUTH_RIGHT, 1])
    smile_ratio = float(np.clip((lip_center_y - mouth_corners_y) / mouth_width, -1.0, 1.0))

    # 4. Head Pose Estimation (Pitch, Yaw, Roll)
    nose = landmarks_np[INDEX_NOSE_TIP]
    chin = landmarks_np[INDEX_CHIN]
    forehead = landmarks_np[INDEX_FOREHEAD]
    left_outer = landmarks_np[INDEX_LEFT_EYE_LEFT]
    right_outer = landmarks_np[INDEX_RIGHT_EYE_RIGHT]

    # Yaw (turn left / right) in degrees
    mid_eyes_x = 0.5 * (left_outer[0] + right_outer[0])
    yaw_deg = float((nose[0] - mid_eyes_x) * 180.0)

    # Pitch (nod up / down) in degrees
    mid_face_y = 0.5 * (forehead[1] + chin[1])
    pitch_deg = float((nose[1] - mid_face_y) * 180.0)

    # Roll (tilt side-to-side) in degrees
    dx = float(right_outer[0] - left_outer[0])
    dy = float(right_outer[1] - left_outer[1])
    roll_deg = float(np.degrees(np.arctan2(dy, dx)))

    return NonManualFeatures(
        left_eyebrow_elevation=left_elevation,
        right_eyebrow_elevation=right_elevation,
        eyebrows_raised=bool(eyebrows_raised),
        eyebrows_furrowed=bool(eyebrows_furrowed),
        mouth_open_ratio=mouth_open_ratio,
        mouth_opened=bool(mouth_opened),
        mouth_smile_ratio=smile_ratio,
        head_pitch=pitch_deg,
        head_yaw=yaw_deg,
        head_roll=roll_deg,
    )
