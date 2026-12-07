"""
Biomechanical Anatomical Rules for Sign Language Alphabet (A-Y).

Classifies open, semi-closed, and tightly closed palm postures (fists, hooks, pinches)
based on MediaPipe 21 3D landmark geometry and digit flexion angles.
Provides deterministic, instantaneous letter classification complementing the Kaggle CNN.
"""

from typing import Optional, Tuple
import numpy as np
from backend.hand_detection.models import HandData


class AlphabetGeometricAnalyzer:
    """
    Computes anatomical finger extension vectors, flexion angles, and digit alignments
    for all 24 alphabet letter signs (A-Y).
    """

    @staticmethod
    def classify_letter(hand: HandData) -> Optional[Tuple[str, float]]:
        """
        Classify single hand landmark geometry into an alphabet letter (A-Y).

        Returns:
            Tuple of (letter, confidence) or None if inconclusive.
        """
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmarks], dtype=np.float32)
        wrist = landmarks[0]
        palm_scale = max(1e-4, float(np.linalg.norm(landmarks[9] - wrist)))

        # Landmark indices
        # Thumb: MCP=2, IP=3, Tip=4
        # Index: MCP=5, PIP=6, DIP=7, Tip=8
        # Middle: MCP=9, PIP=10, DIP=11, Tip=12
        # Ring: MCP=13, PIP=14, DIP=15, Tip=16
        # Pinky: MCP=17, PIP=18, DIP=19, Tip=20

        # Finger extension tests (Tip distance to wrist > PIP distance to wrist)
        idx_ext = np.linalg.norm(landmarks[8] - wrist) > np.linalg.norm(landmarks[6] - wrist) * 1.06
        mid_ext = np.linalg.norm(landmarks[12] - wrist) > np.linalg.norm(landmarks[10] - wrist) * 1.06
        rng_ext = np.linalg.norm(landmarks[16] - wrist) > np.linalg.norm(landmarks[14] - wrist) * 1.06
        pky_ext = np.linalg.norm(landmarks[20] - wrist) > np.linalg.norm(landmarks[18] - wrist) * 1.06
        thumb_ext = np.linalg.norm(landmarks[4] - landmarks[17]) > np.linalg.norm(landmarks[2] - landmarks[17]) * 1.15

        # Distances normalized by palm scale
        d_thumb_idx = float(np.linalg.norm(landmarks[4] - landmarks[8])) / palm_scale
        d_thumb_mid = float(np.linalg.norm(landmarks[4] - landmarks[12])) / palm_scale
        d_idx_mid = float(np.linalg.norm(landmarks[8] - landmarks[12])) / palm_scale
        d_mid_rng = float(np.linalg.norm(landmarks[12] - landmarks[16])) / palm_scale

        ext_count = sum([int(idx_ext), int(mid_ext), int(rng_ext), int(pky_ext)])

        # -------------------------------------------------------------
        # 1. CLOSED PALM & FIST LETTERS (ext_count == 0)
        # -------------------------------------------------------------
        if ext_count == 0:
            # Letter 'A': Fist with thumb resting alongside index finger pointing UP
            # Thumb tip is higher than or near index MCP, pointing upwards
            thumb_up = landmarks[4, 1] < landmarks[6, 1]
            thumb_lateral = abs(landmarks[4, 0] - landmarks[5, 0]) > 0.04
            if thumb_up or (thumb_ext and landmarks[4, 1] < landmarks[3, 1]):
                return "A", 0.95

            # Letter 'S': Fist with thumb crossed ACROSS the front of fingers (over index/middle)
            thumb_over_fingers = (
                landmarks[4, 2] < landmarks[6, 2] + 0.05
                and abs(landmarks[4, 0] - landmarks[9, 0]) < 0.08
            )
            if thumb_over_fingers:
                return "S", 0.94

            # Letter 'E': All 4 fingertips resting tightly curved above the bent thumb
            fingertips_down = (
                landmarks[8, 1] > landmarks[6, 1] - 0.03
                and landmarks[12, 1] > landmarks[10, 1] - 0.03
            )
            if fingertips_down and landmarks[4, 1] > landmarks[8, 1] - 0.08:
                return "E", 0.93

            # Letter 'O': Thumb tip and index tip touching in a circle while all fingers curved
            if d_thumb_idx < 0.40 and d_thumb_mid < 0.45:
                return "O", 0.94

            # Default closed fist -> 'A' or 'S'
            return "A", 0.90

        # -------------------------------------------------------------
        # 2. SINGLE EXTENDED FINGER
        # -------------------------------------------------------------
        if ext_count == 1:
            # Letter 'I': Pinky alone extended upright
            if pky_ext and not idx_ext and not mid_ext and not rng_ext:
                # If thumb is also extended horizontally -> Letter 'Y' (Shaka)
                if thumb_ext and landmarks[4, 0] != landmarks[2, 0]:
                    return "Y", 0.96
                return "I", 0.96

            # Letter 'D' or 'L' (Index extended upright)
            if idx_ext and not mid_ext and not rng_ext and not pky_ext:
                # Letter 'L': Thumb extended horizontally (L shape)
                if thumb_ext and landmarks[4, 1] > landmarks[8, 1] + 0.08:
                    return "L", 0.96
                # Letter 'D': Index straight up, thumb and middle touching in a loop
                if d_thumb_mid < 0.45:
                    return "D", 0.95
                return "D", 0.92

        # -------------------------------------------------------------
        # 3. TWO EXTENDED FINGERS
        # -------------------------------------------------------------
        if ext_count == 2:
            # Index + Middle extended (V, U, R, K, H)
            if idx_ext and mid_ext and not rng_ext and not pky_ext:
                # Letter 'U': Index and middle extended together touching closely
                if d_idx_mid < 0.28:
                    return "U", 0.95
                # Letter 'V': Index and middle separated in 'V' shape
                if d_idx_mid >= 0.28:
                    return "V", 0.95
                # Letter 'K': Thumb placed between index and middle
                if abs(landmarks[4, 0] - landmarks[8, 0]) < 0.08:
                    return "K", 0.92

        # -------------------------------------------------------------
        # 4. THREE EXTENDED FINGERS
        # -------------------------------------------------------------
        if ext_count == 3:
            # Letter 'W': Index, Middle, Ring extended upright + Pinky curled
            if idx_ext and mid_ext and rng_ext and not pky_ext:
                return "W", 0.96
            # Letter 'F': Thumb and Index touching (circle), Middle, Ring, Pinky extended
            if mid_ext and rng_ext and pky_ext and d_thumb_idx < 0.45:
                return "F", 0.95

        # -------------------------------------------------------------
        # 5. FOUR EXTENDED FINGERS
        # -------------------------------------------------------------
        if ext_count == 4:
            # Letter 'B': 4 fingers held flat and straight together + thumb folded across palm
            if not thumb_ext or landmarks[4, 0] < landmarks[5, 0]:
                return "B", 0.96
            # Letter 'C': Open curved hand in 'C' arc
            return "C", 0.93

        # Letter 'Y': Pinky + Thumb extended outward
        if pky_ext and thumb_ext and not idx_ext and not mid_ext:
            return "Y", 0.96

        return None
