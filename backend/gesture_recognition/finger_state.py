"""
Biomechanical Finger State and Geometric Gesture Analyzer for Samvaad.

Extracts joint flexion, extension, fingertip proximity, and hand orientation
to provide robust, invariant gesture recognition for Indian Sign Language (ISL)
and Professional Meeting Communication.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

from backend.hand_detection.models import HandData, HandDetectionResult, LandmarkPoint
from backend.gesture_recognition.models import PredictionResult


@dataclass
class FingerState:
    """Biomechanical extension and curvature state of all 5 digits."""

    thumb_extended: bool
    index_extended: bool
    middle_extended: bool
    ring_extended: bool
    pinky_extended: bool
    thumb_index_touching: bool
    thumb_middle_touching: bool
    thumb_pinky_touching: bool
    fingers_bunched: bool
    extended_count: int
    palm_facing_camera: bool
    is_thumbs_up: bool

    def to_dict(self) -> dict:
        return {
            "thumb": self.thumb_extended,
            "index": self.index_extended,
            "middle": self.middle_extended,
            "ring": self.ring_extended,
            "pinky": self.pinky_extended,
            "extended_count": self.extended_count,
            "thumb_index_touching": self.thumb_index_touching,
            "fingers_bunched": self.fingers_bunched,
            "is_thumbs_up": self.is_thumbs_up,
        }


class FingerStateAnalyzer:
    """
    Computes anatomical finger extension vectors, Euclidean distances, and geometric sign classifications.
    """

    @staticmethod
    def analyze_hand(hand: HandData) -> FingerState:
        """
        Analyze 21 3D landmarks of a single hand.
        """
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmarks], dtype=np.float32)
        wrist = landmarks[0]

        # Normalization scale (wrist to middle MCP distance)
        palm_scale = max(1e-4, float(np.linalg.norm(landmarks[9] - wrist)))

        # 1. Four fingers extension (Tip further from wrist than PIP joint)
        # Index: Tip (8), PIP (6), MCP (5)
        idx_ext = np.linalg.norm(landmarks[8] - wrist) > np.linalg.norm(landmarks[6] - wrist) * 1.08
        # Middle: Tip (12), PIP (10), MCP (9)
        mid_ext = np.linalg.norm(landmarks[12] - wrist) > np.linalg.norm(landmarks[10] - wrist) * 1.08
        # Ring: Tip (16), PIP (14), MCP (13)
        rng_ext = np.linalg.norm(landmarks[16] - wrist) > np.linalg.norm(landmarks[14] - wrist) * 1.08
        # Pinky: Tip (20), PIP (18), MCP (17)
        pky_ext = np.linalg.norm(landmarks[20] - wrist) > np.linalg.norm(landmarks[18] - wrist) * 1.08

        # 2. Thumb extension
        # Thumb tip (4) distance from Pinky MCP (17) vs Thumb MCP (2)
        thumb_ext = np.linalg.norm(landmarks[4] - landmarks[17]) > np.linalg.norm(landmarks[2] - landmarks[17]) * 1.15

        # 3. Fingertip proximity metrics (normalized by palm scale)
        d_thumb_idx = float(np.linalg.norm(landmarks[4] - landmarks[8])) / palm_scale
        d_thumb_mid = float(np.linalg.norm(landmarks[4] - landmarks[12])) / palm_scale
        d_thumb_pky = float(np.linalg.norm(landmarks[4] - landmarks[20])) / palm_scale
        d_idx_mid = float(np.linalg.norm(landmarks[8] - landmarks[12])) / palm_scale

        thumb_idx_touch = d_thumb_idx < 0.45
        thumb_mid_touch = d_thumb_mid < 0.45
        thumb_pky_touch = d_thumb_pky < 0.50

        # Bunched fingers (Food/More/Pinch)
        fingers_bunched = d_thumb_idx < 0.50 and d_thumb_mid < 0.50 and not (idx_ext and mid_ext and rng_ext and pky_ext)

        # Thumbs up: Thumb pointing upward (Y lower on screen) while 4 fingers curled
        is_thumbs_up = (
            not idx_ext and not mid_ext and not rng_ext and not pky_ext
            and landmarks[4, 1] < landmarks[2, 1] - 0.05
        )

        ext_count = sum([int(idx_ext), int(mid_ext), int(rng_ext), int(pky_ext), int(thumb_ext)])

        # Palm orientation check: Z coordinate of MCP joints vs wrist
        palm_facing = landmarks[9, 2] < wrist[2] + 0.10

        return FingerState(
            thumb_extended=bool(thumb_ext),
            index_extended=bool(idx_ext),
            middle_extended=bool(mid_ext),
            ring_extended=bool(rng_ext),
            pinky_extended=bool(pky_ext),
            thumb_index_touching=bool(thumb_idx_touch),
            thumb_middle_touching=bool(thumb_mid_touch),
            thumb_pinky_touching=bool(thumb_pky_touch),
            fingers_bunched=bool(fingers_bunched),
            extended_count=ext_count,
            palm_facing_camera=bool(palm_facing),
            is_thumbs_up=bool(is_thumbs_up),
        )

    @classmethod
    def classify_geometric(
        cls,
        hand: HandData,
        is_meeting_mode: bool = False,
    ) -> Optional[Tuple[str, float]]:
        """
        Classify static ISL or Meeting gesture using biomechanical finger state rules.

        Args:
            hand: Single hand detection data.
            is_meeting_mode: If True, uses meeting conversation semantics.

        Returns:
            Tuple of (label, confidence) or None if posture requires ML fallback.
        """
        state = cls.analyze_hand(hand)

        # 1. OK SIGN / IMPORTANT
        if state.thumb_index_touching and state.middle_extended and state.pinky_extended:
            return ("IMPORTANT", 0.95) if is_meeting_mode else ("OK", 0.95)

        # 2. 3-FINGER EXTENDED ('W' Sign): WATER / NEXT_TOPIC
        if state.index_extended and state.middle_extended and state.ring_extended and not state.pinky_extended:
            return ("NEXT_TOPIC", 0.94) if is_meeting_mode else ("WATER", 0.94)

        # 3. PINKY EXTENDED ALONE: REPEAT / BATHROOM
        if state.pinky_extended and not state.index_extended and not state.middle_extended and not state.ring_extended:
            return ("REPEAT", 0.95) if is_meeting_mode else ("BATHROOM", 0.95)

        # 4. THUMBS UP / FIST: AGREE / YES
        if state.is_thumbs_up:
            return ("AGREE", 0.96) if is_meeting_mode else ("YES", 0.95)
        if state.extended_count == 0:
            return ("AGREE", 0.90) if is_meeting_mode else ("YES", 0.90)

        # 5. TWO FINGERS EXTENDED ('V'): DISAGREE / NO
        if state.index_extended and state.middle_extended and not state.ring_extended and not state.pinky_extended:
            return ("DISAGREE", 0.94) if is_meeting_mode else ("NO", 0.93)

        # 6. OPEN 5-FINGER PALM: WAIT_MOMENT / HELLO
        if state.extended_count >= 4 and state.index_extended and state.middle_extended and state.ring_extended and state.pinky_extended:
            return ("WAIT_MOMENT", 0.94) if is_meeting_mode else ("HELLO", 0.94)

        # 7. FINGERTIPS BUNCHED / PINCH: GREAT_IDEA / FOOD
        if state.fingers_bunched:
            return ("GREAT_IDEA", 0.92) if is_meeting_mode else ("FOOD", 0.92)

        # 8. INDEX POINTING UPRIGHT: QUESTION / I_ME
        if state.index_extended and not state.middle_extended and not state.ring_extended and not state.pinky_extended:
            return ("QUESTION", 0.95) if is_meeting_mode else ("I_ME", 0.92)

        # 9. THUMB EXTENDED ALONE: HELP
        if state.thumb_extended and not state.index_extended and not state.middle_extended:
            return "HELP", 0.88

        return None
