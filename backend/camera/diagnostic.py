"""
Real-Time Camera and Hand Detection Diagnostic Tool for Samvaad.

Visualizes raw camera feed, MediaPipe hand tracking sensitivity, face mesh,
and static sign prediction live with adjustable sensitivity thresholds.
"""

import logging
import sys
import time
from pathlib import Path

# Ensure project root is on Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from backend.config.settings import Settings
from backend.camera.camera import CameraManager
from backend.hand_detection.detector import HandDetector
from backend.hand_detection.visualizer import HandVisualizer
from backend.face_detection.detector import FaceDetector
from backend.face_detection.visualizer import FaceVisualizer
from backend.gesture_recognition.classifier import StaticGestureClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_diagnostic(camera_index: int = 0) -> None:
    """
    Run interactive camera & hand detection diagnostic studio.
    """
    settings = Settings()
    settings.camera.camera_index = camera_index
    settings.hand_detection.min_detection_confidence = 0.25
    settings.hand_detection.min_tracking_confidence = 0.25

    print("=" * 65)
    print("  SAMVAAD — Real-Time Hand Detection & Camera Diagnostic Studio  ")
    print("=" * 65)
    print("  Initializing camera device index:", camera_index)
    print("  Controls:")
    print("    [+] / [=] : Increase detection sensitivity (lower threshold)")
    print("    [-] / [_] : Decrease detection sensitivity (higher threshold)")
    print("    [M]       : Toggle mirror mode")
    print("    [Q] / ESC : Exit diagnostic")
    print("=" * 65)

    cam = CameraManager(config=settings.camera)
    hand_det = HandDetector(config=settings.hand_detection)
    hand_vis = HandVisualizer()
    face_det = FaceDetector(config=settings.face_detection)
    face_vis = FaceVisualizer()
    classifier = StaticGestureClassifier(config=settings.gesture_model)

    try:
        cam.start()
    except Exception as e:
        print(f"\n[ERROR] Could not open camera {camera_index}: {e}")
        print("Tip: Check if another application (e.g. browser, Zoom, Teams) is using the camera.")
        return

    win_name = "Samvaad Hand Detection Diagnostic"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1024, 768)

    detection_conf = 0.30

    try:
        while True:
            frame = cam.read_frame()
            h, w = frame.shape[:2]

            # Process Hands and Face
            hand_res = hand_det.process(frame)
            face_res = face_det.process(frame)
            pred = classifier.predict(hand_res)

            display = frame.copy()

            # 1. Draw Hand Skeletal Landmarks
            if hand_res.has_hands:
                hand_vis.draw_results(display, hand_res)

            # 2. Draw Face Mesh
            if face_res.has_face:
                face_vis.draw_results(display, face_res)

            # 3. Diagnostic HUD Overlay
            # Top Banner
            banner_bg = display.copy()
            cv2.rectangle(banner_bg, (0, 0), (w, 80), (10, 14, 20), -1)
            cv2.addWeighted(banner_bg, 0.85, display, 0.15, 0, display)

            # Status Indicators
            fps = cam.current_fps
            cv2.putText(display, f"FPS: {fps:.1f}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 242, 254), 2)
            cv2.putText(display, f"Sensitivity Thresh: {detection_conf:.2f}", (140, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1)

            hands_color = (0, 255, 128) if hand_res.has_hands else (0, 100, 255)
            cv2.putText(display, f"Hands Detected: {hand_res.detected_count}", (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.70, hands_color, 2)

            face_status = "Active" if face_res.has_face else "None"
            cv2.putText(display, f"Face: {face_status}", (260, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (200, 215, 230), 1)

            # Gesture prediction badge
            pred_text = f"Sign: {pred.label} ({int(pred.confidence * 100)}%)" if hand_res.has_hands else "Sign: (Hold hand up to camera)"
            cv2.putText(display, pred_text, (450, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 255, 180), 2)

            # 4. Live Finger State HUD Bar (Above Footer)
            if hand_res.has_hands:
                from backend.gesture_recognition.finger_state import FingerStateAnalyzer
                f_state = FingerStateAnalyzer.analyze_hand(hand_res.hands[0])
                state_bg = display.copy()
                cv2.rectangle(state_bg, (0, h - 72), (w, h - 38), (14, 18, 26), -1)
                cv2.addWeighted(state_bg, 0.85, display, 0.15, 0, display)

                t_col = (0, 255, 128) if f_state.thumb_extended else (100, 110, 130)
                i_col = (0, 255, 128) if f_state.index_extended else (100, 110, 130)
                m_col = (0, 255, 128) if f_state.middle_extended else (100, 110, 130)
                r_col = (0, 255, 128) if f_state.ring_extended else (100, 110, 130)
                p_col = (0, 255, 128) if f_state.pinky_extended else (100, 110, 130)

                cv2.putText(display, "DIGITS:", (16, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 220, 240), 1)
                cv2.putText(display, f"Thumb: {'EXT' if f_state.thumb_extended else 'FOLD'}", (80, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, t_col, 1)
                cv2.putText(display, f"Index: {'EXT' if f_state.index_extended else 'FOLD'}", (200, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, i_col, 1)
                cv2.putText(display, f"Middle: {'EXT' if f_state.middle_extended else 'FOLD'}", (310, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, m_col, 1)
                cv2.putText(display, f"Ring: {'EXT' if f_state.ring_extended else 'FOLD'}", (430, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, r_col, 1)
                cv2.putText(display, f"Pinky: {'EXT' if f_state.pinky_extended else 'FOLD'}", (530, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, p_col, 1)

            # Bottom instruction footer
            footer_bg = display.copy()
            cv2.rectangle(footer_bg, (0, h - 36), (w, h), (10, 14, 20), -1)
            cv2.addWeighted(footer_bg, 0.85, display, 0.15, 0, display)
            cv2.putText(display, "Hold your hand open 1.5 - 3 ft from camera | Keys: [+] Increase Sensitivity | [-] Decrease | [Q] Quit",
                        (14, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 190, 200), 1)

            cv2.imshow(win_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            elif key in (ord('+'), ord('=')):
                detection_conf = max(0.10, detection_conf - 0.05)
                hand_det.config.min_detection_confidence = detection_conf
                hand_det._init_detector()
                print(f"Sensitivity increased (threshold = {detection_conf:.2f})")
            elif key in (ord('-'), ord('_')):
                detection_conf = min(0.90, detection_conf + 0.05)
                hand_det.config.min_detection_confidence = detection_conf
                hand_det._init_detector()
                print(f"Sensitivity decreased (threshold = {detection_conf:.2f})")
            elif key in (ord('m'), ord('M')):
                cam.config.mirror = not cam.config.mirror

    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_diagnostic()
