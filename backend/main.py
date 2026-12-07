"""
Samvaad (SignBridge) — Main Application Entry Point.
Phase 15: Natural Language Translation & Text-to-Speech (TTS) Voice Synthesis.

Connects camera video stream, hand tracking, face mesh, expression classification,
gesture recognition, temporal smoothing, multimodal fusion, sentence formation,
dialogue context memory, natural language translation, and voice synthesis.
"""

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path

# Ensure project root is on Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from backend.config.settings import Settings
from backend.config.logging_config import setup_logging
from backend.camera.camera import CameraManager
from backend.camera.exceptions import (
    CameraError,
    CameraUnavailableError,
    CameraDisconnectedError,
    CameraReadError,
)
from backend.hand_detection.detector import HandDetector
from backend.hand_detection.visualizer import HandVisualizer
from backend.hand_detection.models import HandDetectionResult
from backend.face_detection.detector import FaceDetector
from backend.face_detection.visualizer import FaceVisualizer
from backend.face_detection.models import FaceDetectionResult
from backend.expression_recognition.classifier import FacialExpressionClassifier
from backend.expression_recognition.smoother import ExpressionSmoother
from backend.expression_recognition.models import SmoothedExpression
from backend.gesture_recognition.classifier import StaticGestureClassifier
from backend.gesture_recognition.smoother import TemporalSmoother
from backend.gesture_recognition.models import PredictionResult, SmoothedPrediction
from backend.multimodal_fusion.engine import MultimodalFusionEngine
from backend.multimodal_fusion.models import FusedSemanticToken, SemanticMood, UrgencyLevel
from backend.conversation.context_manager import ConversationContextManager
from backend.conversation.models import ConversationTopic
from backend.translation.translator import GlossTranslator
from backend.translation.models import TargetLanguage
from backend.tts.audio_player import AsyncSpeechPlayer
from backend.sentence_formation.engine import SentenceFormationEngine
from backend.sentence_formation.models import Sentence, SentenceEventType

logger = logging.getLogger("backend.main")

_stop_requested = False


def _signal_handler(signum, frame):
    """Handle OS shutdown signals (SIGINT, SIGTERM) cleanly."""
    global _stop_requested
    logger.info("Received termination signal (%s). Initiating clean shutdown...", signum)
    _stop_requested = True


def draw_hud(
    frame: np.ndarray,
    cam_stats: dict,
    hand_result: HandDetectionResult,
    face_result: FaceDetectionResult,
    smoothed_pred: SmoothedPrediction,
    smoothed_expr: SmoothedExpression,
    fused_token: FusedSemanticToken,
    active_topic: ConversationTopic,
    active_sentence: Sentence,
    translated_text: str,
    recent_dialogue: list[str],
    tts_active: bool,
    tts_speaking: bool = False,
    target_lang: TargetLanguage = TargetLanguage.ENGLISH,
    mirror_mode: bool = True,
    show_landmarks: bool = True,
    show_face_mesh: bool = True,
    confidence_threshold: float = 0.70,
    alphabet_mode: bool = False,
    is_meeting_mode: bool = True,
    spelling_preview: str = "",
    spelling_suggestions: list[str] = None,
) -> np.ndarray:
    """
    Draw clean, aesthetic diagnostic HUD overlay for Meeting & Professional Communication.
    """
    h, w = frame.shape[:2]

    # 1. Top Header Bar
    header_h = 44
    header_overlay = frame.copy()
    cv2.rectangle(header_overlay, (0, 0), (w, header_h), (18, 22, 28), -1)
    cv2.addWeighted(header_overlay, 0.82, frame, 0.18, 0, frame)

    # Top Header Title & Mode
    if alphabet_mode:
        mode_text = "[A-Z FINGER-SPELLING (MNIST)]"
        mode_col = (0, 240, 255)
    elif is_meeting_mode:
        mode_text = "[MEETING & CONVERSATION MODE]"
        mode_col = (0, 255, 128)
    else:
        mode_text = "[ISL WORDS MODE]"
        mode_col = (255, 200, 80)

    cv2.putText(frame, "SAMVAAD — AI MEETING ASSISTANT", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, mode_text, (370, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, mode_col, 2, cv2.LINE_AA)

    # Voice Synthesis & Topic Status Pill
    voice_status = "SPEAKING" if tts_speaking else ("VOICE ON" if tts_active else "MUTED")
    voice_col = (0, 255, 255) if tts_speaking else ((0, 255, 128) if tts_active else (140, 150, 160))
    status_pill = f"[{target_lang.value}] TTS: {voice_status} | {active_topic.value}"
    cv2.circle(frame, (w - 380, 22), 6, voice_col, -1)
    cv2.putText(frame, status_pill, (w - 365, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.40, voice_col, 1, cv2.LINE_AA)

    # 2. Left Telemetry Panel
    panel_w = 260
    panel_h = 180
    panel_x = 16
    panel_y = header_h + 12
    panel_overlay = frame.copy()
    cv2.rectangle(panel_overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (15, 18, 24), -1)
    cv2.addWeighted(panel_overlay, 0.70, frame, 0.30, 0, frame)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (50, 60, 75), 1)

    fps_val = cam_stats.get("current_fps", 0.0)
    fps_color = (0, 255, 128) if fps_val >= 24 else (0, 165, 255)

    hands_count = hand_result.detected_count
    hands_status = f"{hands_count} Hand(s)" if hands_count > 0 else "None"
    hands_color = (0, 255, 128) if hands_count > 0 else (140, 150, 160)

    face_count = face_result.detected_count
    face_status = f"{face_count} Face(s)" if face_count > 0 else "None"
    face_color = (0, 220, 255) if face_count > 0 else (140, 150, 160)

    telemetry = [
        ("Resolution:", f"{w}x{h}"),
        ("Camera FPS:", f"{fps_val:.1f} fps", fps_color),
        ("Hands Detected:", hands_status, hands_color),
        ("Hand Latency:", f"{hand_result.inference_time_ms:.1f} ms", (200, 220, 255)),
        ("Face Tracking:", face_status, face_color),
        ("Face Latency:", f"{face_result.inference_time_ms:.1f} ms", (200, 220, 255)),
        ("Target Lang:", target_lang.value, (255, 220, 100)),
    ]

    for i, item in enumerate(telemetry):
        label = item[0]
        val = item[1]
        val_col = item[2] if len(item) > 2 else (255, 255, 255)
        y_pos = panel_y + 20 + (i * 22)
        cv2.putText(frame, label, (panel_x + 10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 190, 205), 1, cv2.LINE_AA)
        cv2.putText(frame, val, (panel_x + 135, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.40, val_col, 1, cv2.LINE_AA)

    # 3. RECOGNIZED SIGN HERO CARD (Top Right)
    hero_w = 340
    hero_h = 125
    hero_x = w - hero_w - 16
    hero_y = header_h + 12
    hero_overlay = frame.copy()
    cv2.rectangle(hero_overlay, (hero_x, hero_y), (hero_x + hero_w, hero_y + hero_h), (12, 16, 22), -1)
    cv2.addWeighted(hero_overlay, 0.85, frame, 0.15, 0, frame)

    active_label = smoothed_pred.stable_label
    if active_label in ("No Hand Detected", "Model Not Loaded"):
        border_col = (60, 70, 85)
        sign_col = (150, 160, 175)
    elif active_label == "Uncertain":
        border_col = (0, 165, 255)
        sign_col = (0, 200, 255)
    else:
        border_col = (0, 255, 128)
        sign_col = (0, 255, 128)

    cv2.rectangle(frame, (hero_x, hero_y), (hero_x + hero_w, hero_y + hero_h), border_col, 2)
    card_title = "DETECTED LETTER (MNIST):" if alphabet_mode else "RECOGNIZED SIGN (SMOOTHED):"
    cv2.putText(frame, card_title, (hero_x + 12, hero_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 190, 205), 1, cv2.LINE_AA)

    display_sign = active_label if len(active_label) <= 14 else active_label[:12] + ".."
    cv2.putText(frame, display_sign, (hero_x + 12, hero_y + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.95, sign_col, 2, cv2.LINE_AA)

    conf_pct = int(smoothed_pred.stable_confidence * 100)
    cv2.putText(frame, f"Confidence: {conf_pct}%", (hero_x + 12, hero_y + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 215, 230), 1, cv2.LINE_AA)

    bar_w = hero_w - 24
    bar_h = 6
    bx = hero_x + 12
    by = hero_y + 84
    cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (35, 40, 50), -1)
    bar_fill = int(bar_w * smoothed_pred.stable_confidence)
    if bar_fill > 0:
        cv2.rectangle(frame, (bx, by), (bx + bar_fill, by + bar_h), sign_col, -1)

    stab_pct = int(smoothed_pred.stability_ratio * 100)
    cv2.putText(frame, f"Stability: {stab_pct}% | Latency: {smoothed_pred.latency_ms:.1f}ms", (hero_x + 12, hero_y + 106), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 175, 195), 1, cv2.LINE_AA)

    # 4. FUSED MULTIMODAL INTENT CARD (Below Sign Card)
    fused_y = hero_y + hero_h + 8
    fused_h = 95
    fused_overlay = frame.copy()
    cv2.rectangle(fused_overlay, (hero_x, fused_y), (hero_x + hero_w, fused_y + fused_h), (14, 18, 26), -1)
    cv2.addWeighted(fused_overlay, 0.85, frame, 0.15, 0, frame)

    if fused_token.urgency_level == UrgencyLevel.EMERGENCY:
        fused_border = (0, 0, 255)
        fused_text_col = (0, 100, 255)
    elif fused_token.semantic_mood == SemanticMood.INTERROGATIVE:
        fused_border = (0, 220, 255)
        fused_text_col = (0, 240, 255)
    elif fused_token.semantic_mood == SemanticMood.ENTHUSIASTIC:
        fused_border = (0, 255, 128)
        fused_text_col = (0, 255, 128)
    else:
        fused_border = (120, 80, 200)
        fused_text_col = (200, 215, 235)

    cv2.rectangle(frame, (hero_x, fused_y), (hero_x + hero_w, fused_y + fused_h), fused_border, 1)
    
    if alphabet_mode and spelling_preview:
        cv2.putText(frame, "SPELLING ACCUMULATOR:", (hero_x + 12, fused_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 190, 215), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Word: '{spelling_preview}'", (hero_x + 12, fused_y + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 240, 255), 2, cv2.LINE_AA)
        sugg_str = f"Suggestions: {', '.join(spelling_suggestions)}" if spelling_suggestions else "Auto-commit on pause..."
        cv2.putText(frame, sugg_str[:40], (hero_x + 12, fused_y + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 190, 210), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "MULTIMODAL FUSED INTENT:", (hero_x + 12, fused_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 190, 215), 1, cv2.LINE_AA)
        cv2.putText(frame, fused_token.fused_text, (hero_x + 12, fused_y + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.70, fused_text_col, 2, cv2.LINE_AA)
        sub_intent = f"[{fused_token.intent_label}] Mood: {fused_token.semantic_mood.value}"
        if len(sub_intent) > 36:
            sub_intent = sub_intent[:33] + ".."
        cv2.putText(frame, sub_intent, (hero_x + 12, fused_y + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 185, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Face: {smoothed_expr.cautious_description}", (hero_x + 12, fused_y + 86), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 160, 180), 1, cv2.LINE_AA)

    # 5. LIVE TRANSLATED SENTENCE & DIALOGUE BANNER (Bottom Middle)
    banner_margin = 16
    banner_h = 135
    banner_w = w - (banner_margin * 2)
    banner_x = banner_margin
    banner_y = h - banner_h - 48

    banner_overlay = frame.copy()
    cv2.rectangle(banner_overlay, (banner_x, banner_y), (banner_x + banner_w, banner_y + banner_h), (12, 16, 24), -1)
    cv2.addWeighted(banner_overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (banner_x, banner_y), (banner_x + banner_w, banner_y + banner_h), (0, 180, 220), 1)

    banner_header = f"SIGNER STATEMENT — NATURAL SPEECH ({target_lang.value}):"
    cv2.putText(frame, banner_header, (banner_x + 14, banner_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

    # Display translated natural sentence
    display_speech = translated_text or active_sentence.formatted_text
    if display_speech:
        if len(display_speech) > 65:
            display_speech = "..." + display_speech[-62:]
        cv2.putText(frame, f"\"{display_speech}\"", (banner_x + 14, banner_y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "(Ready to sign / speak in meeting...)", (banner_x + 14, banner_y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 145, 165), 1, cv2.LINE_AA)

    # Meeting Dialogue Transcript stream
    cv2.putText(frame, "LIVE MEETING TRANSCRIPT:", (banner_x + 14, banner_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 180), 1, cv2.LINE_AA)
    if recent_dialogue:
        last_turn_str = recent_dialogue[-1]
        if len(last_turn_str) > 75:
            last_turn_str = last_turn_str[:72] + "..."
        speaker_col = (100, 220, 255) if "[Signer]" in last_turn_str else (255, 210, 100)
        cv2.putText(frame, last_turn_str, (banner_x + 14, banner_y + 102), cv2.FONT_HERSHEY_SIMPLEX, 0.42, speaker_col, 1, cv2.LINE_AA)
        if len(recent_dialogue) > 1:
            prev_turn_str = recent_dialogue[-2]
            if len(prev_turn_str) > 75:
                prev_turn_str = prev_turn_str[:72] + "..."
            prev_col = (100, 220, 255) if "[Signer]" in prev_turn_str else (255, 210, 100)
            cv2.putText(frame, prev_turn_str, (banner_x + 14, banner_y + 122), cv2.FONT_HERSHEY_SIMPLEX, 0.38, prev_col, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "(No previous discussion turns recorded yet)", (banner_x + 14, banner_y + 102), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 135, 150), 1, cv2.LINE_AA)

    # 6. Bottom Controls Bar
    footer_h = 42
    footer_y = h - footer_h
    footer_overlay = frame.copy()
    cv2.rectangle(footer_overlay, (0, footer_y), (w, h), (18, 22, 28), -1)
    cv2.addWeighted(footer_overlay, 0.85, frame, 0.15, 0, frame)

    quick_text = "[1] Agree  [2] Question  [3] Repeat  [4] Next Topic  [5] Share Screen  [6] Idea  [7] Thanks  [8] Hear Me?"
    keys_text = "Keys: [M] Meeting Mode | [A] A-Z Spelling | [ENTER] Commit/Speak | [H] Hindi/Eng | [P] Partner Reply | [Q] Exit"
    cv2.putText(frame, quick_text, (16, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 240, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, keys_text, (16, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 220, 235), 1, cv2.LINE_AA)

    return frame


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Samvaad — Real-Time Multimodal Sign Language Communication")
    parser.add_argument("--camera-index", "-c", type=int, default=None, help="Camera device index")
    parser.add_argument("--width", "-W", type=int, default=None, help="Capture width")
    parser.add_argument("--height", "-H", type=int, default=None, help="Capture height")
    parser.add_argument("--threshold", "-t", type=float, default=None, help="Confidence threshold (default: 0.70)")
    parser.add_argument("--model-path", "-m", default=None, help="Path to static gesture model bundle")
    parser.add_argument("--no-face", action="store_true", help="Disable face tracking")
    parser.add_argument("--no-tts", action="store_true", help="Disable voice synthesis")
    parser.add_argument("--lang", default="ENGLISH", choices=["ENGLISH", "HINDI"], help="Target translation language")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirror mode")
    parser.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> int:
    global _stop_requested

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    args = parse_arguments()
    app_settings = Settings()
    if args.log_level:
        app_settings.log_level = args.log_level
    setup_logging(app_settings.log_level)

    logger.info("=" * 70)
    logger.info("Initializing %s — %s", app_settings.app_name, app_settings.phase)
    logger.info("=" * 70)

    if args.camera_index is not None:
        app_settings.camera.camera_index = args.camera_index
    if args.width is not None:
        app_settings.camera.width = args.width
    if args.height is not None:
        app_settings.camera.height = args.height
    if args.no_mirror:
        app_settings.camera.mirror = False
    if args.no_face:
        app_settings.face_detection.enabled = False
    if args.no_tts:
        app_settings.tts.enabled = False
    if args.lang:
        app_settings.translation.target_language = args.lang
    if args.threshold is not None:
        app_settings.gesture_model.min_confidence_threshold = args.threshold
    if args.model_path is not None:
        app_settings.gesture_model.model_path = args.model_path

    # Initialize Modules
    cam_manager = CameraManager(config=app_settings.camera)
    hand_detector = HandDetector(config=app_settings.hand_detection)
    hand_visualizer = HandVisualizer()
    face_detector = FaceDetector(config=app_settings.face_detection)
    face_visualizer = FaceVisualizer()

    expression_classifier = FacialExpressionClassifier(config=app_settings.expression)
    expression_smoother = ExpressionSmoother(config=app_settings.expression)
    fusion_engine = MultimodalFusionEngine(config=app_settings.fusion)
    context_manager = ConversationContextManager(config=app_settings.conversation)
    translator = GlossTranslator(config=app_settings.translation)
    speech_player = AsyncSpeechPlayer(config=app_settings.tts)

    from backend.two_handed.classifier import TwoHandedSignClassifier
    from backend.dynamic_gesture.classifier import DynamicGestureClassifier
    from backend.gesture_recognition.mnist_classifier import SignLanguageMNISTClassifier
    from backend.gesture_recognition.finger_state import FingerStateAnalyzer
    from backend.gesture_recognition.spelling_assembler import SpellingAssembler

    # Initialize Classifiers
    classifier = StaticGestureClassifier(config=app_settings.gesture_model)
    two_handed_classifier = TwoHandedSignClassifier()
    dynamic_classifier = DynamicGestureClassifier(config=app_settings.dynamic_model)
    mnist_classifier = SignLanguageMNISTClassifier()
    spelling_assembler = SpellingAssembler()

    smoother = TemporalSmoother(
        config=app_settings.smoothing,
        confidence_threshold=app_settings.gesture_model.min_confidence_threshold,
    )
    sentence_engine = SentenceFormationEngine(config=app_settings.sentence)

    show_landmarks = True
    show_face_mesh = False
    alphabet_spelling_mode = False
    is_meeting_mode = True
    target_lang = TargetLanguage(app_settings.translation.target_language)
    last_translated_text = ""
    last_hand_bbox = None
    last_hand_time = 0.0
    window_name = "Samvaad — AI Meeting & Multimodal Communication Assistant"
    snapshot_dir = Path("data/snapshots")
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    threshold_presets = [0.60, 0.70, 0.80, 0.90]

    def trigger_quick_meeting_action(gloss_tag: str):
        nonlocal last_translated_text
        sentence_engine.clear_sentence()
        trans = translator.translate([gloss_tag], target_language=target_lang)
        speak_text = trans.translated_text
        context_manager.add_signer_turn(
            text=speak_text,
            intent=gloss_tag,
            glosses=[gloss_tag],
        )
        last_translated_text = speak_text
        if app_settings.tts.auto_speak and speak_text:
            speech_player.speak(speak_text)
        logger.info("[Meeting Signer Action]: '%s'", speak_text)

    try:
        cam_manager.start()
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, app_settings.camera.width, app_settings.camera.height)

        logger.info("Samvaad Meeting Communication Assistant active. Press [Q] or [ESC] to exit.")

        while not _stop_requested:
            try:
                frame = cam_manager.read_frame()
            except CameraReadError as e:
                logger.warning("Frame read warning: %s", e)
                time.sleep(0.01)
                continue
            except CameraDisconnectedError as e:
                logger.error("Camera Disconnected: %s", e)
                break

            now_time = time.time()

            # 1. Hand Detection
            hand_result = hand_detector.process(frame)

            # 2. Face Detection & Non-Manual Cues
            face_result = face_detector.process(frame)

            # 3. Facial Expression Classification & Smoothing
            raw_expression = expression_classifier.classify(face_result)
            smoothed_expression = expression_smoother.update(raw_expression)

            # 4. Multimodal Gesture Recognition (Meeting, Static, Two-Handed, Dynamic, or MNIST Alphabet)
            if alphabet_spelling_mode:
                if hand_result.has_hands:
                    primary_hand = hand_result.hands[0]
                    h_img, w_img = frame.shape[:2]
                    xs = [int(lm.x * w_img) for lm in primary_hand.landmarks]
                    ys = [int(lm.y * h_img) for lm in primary_hand.landmarks]
                    cx = (min(xs) + max(xs)) // 2
                    cy = (min(ys) + max(ys)) // 2
                    box_dim = int(max(max(xs) - min(xs), max(ys) - min(ys)) * 1.45)
                    box_dim = max(80, box_dim)
                    x1, x2 = max(0, cx - box_dim // 2), min(w_img, cx + box_dim // 2)
                    y1, y2 = max(0, cy - box_dim // 2), min(h_img, cy + box_dim // 2)

                    last_hand_bbox = (x1, y1, x2, y2)
                    last_hand_time = now_time

                    crop = frame[y1:y2, x1:x2]
                    raw_prediction = mnist_classifier.predict_crop_from_bgr(crop, hand_data=primary_hand)
                elif last_hand_bbox is not None and (now_time - last_hand_time < 0.70):
                    # Closed fist hysteresis fallback
                    x1, y1, x2, y2 = last_hand_bbox
                    crop = frame[y1:y2, x1:x2]
                    raw_prediction = mnist_classifier.predict_crop_from_bgr(crop, hand_data=None)
                else:
                    raw_prediction = classifier.predict(hand_result, is_meeting_mode=is_meeting_mode)

                # Update finger-spelling assembler
                _, completed_word = spelling_assembler.update(
                    letter=raw_prediction.label,
                    confidence=raw_prediction.confidence,
                    is_recognized=raw_prediction.is_recognized,
                )
                if completed_word:
                    sentence_engine.process_prediction(
                        label=completed_word,
                        confidence=0.95,
                        is_recognized=True,
                    )
            elif hand_result.detected_count >= 2:
                # Two-handed compound sign recognition
                two_hand_res = two_handed_classifier.classify(hand_result)
                if two_hand_res.is_two_handed and two_hand_res.label in ("NAMASTE", "HOUSE", "BOOK", "SHARE_SCREEN"):
                    raw_prediction = PredictionResult(
                        label=two_hand_res.label,
                        confidence=two_hand_res.confidence,
                        is_uncertain=False,
                        raw_class=two_hand_res.label,
                        raw_confidence=two_hand_res.confidence,
                    )
                else:
                    raw_prediction = classifier.predict(hand_result, is_meeting_mode=is_meeting_mode)
            else:
                # Single-hand hybrid recognition (FingerState + ML)
                raw_prediction = classifier.predict(hand_result, is_meeting_mode=is_meeting_mode)

            # 5. Temporal Gesture Smoothing
            smoothed_prediction = smoother.update(raw_prediction)

            # 6. Multimodal Sign + Expression Fusion
            fused_token = fusion_engine.fuse_instant(
                sign_pred=smoothed_prediction,
                expr_pred=smoothed_expression,
            )

            # 7. Word Buffer & Sentence Formation State Machine
            if not alphabet_spelling_mode:
                sentence_event = sentence_engine.process_prediction(
                    label=smoothed_prediction.stable_label,
                    confidence=smoothed_prediction.stable_confidence,
                    is_recognized=smoothed_prediction.is_recognized,
                )
            else:
                sentence_event = None

            # 8. Real-Time Translation (Active Sentence or Instant Sign Preview with Multimodal Modifiers)
            if sentence_engine.active_sentence.raw_glosses:
                trans_res = translator.translate(
                    sentence_engine.active_sentence.raw_glosses,
                    target_language=target_lang,
                    fused_token=fused_token,
                )
                last_translated_text = trans_res.translated_text
            elif smoothed_prediction.is_recognized and not alphabet_spelling_mode:
                trans_res = translator.translate(
                    [smoothed_prediction.stable_label],
                    target_language=target_lang,
                    fused_token=fused_token,
                )
                last_translated_text = trans_res.translated_text
            elif alphabet_spelling_mode and spelling_assembler.current_word:
                last_translated_text = f"Spelling: {spelling_assembler.current_word}"
            elif not sentence_engine.active_sentence.raw_glosses and not alphabet_spelling_mode:
                last_translated_text = ""

            # 9. Handle Automated Sentence Commitment Event (Timeout commit)
            if sentence_event and sentence_event.event_type == SentenceEventType.SENTENCE_COMMITTED and sentence_event.sentence:
                committed_sent = sentence_event.sentence
                final_trans = translator.translate(
                    committed_sent.raw_glosses,
                    target_language=target_lang,
                    fused_token=fused_token,
                )
                speak_text = final_trans.translated_text or committed_sent.formatted_text

                context_manager.add_signer_turn(
                    text=speak_text,
                    intent=fused_token.intent_label,
                    glosses=committed_sent.raw_glosses,
                )

                if app_settings.tts.auto_speak and speak_text:
                    speech_player.speak(speak_text)

            # 10. Render Overlays
            display_frame = frame.copy()
            if show_landmarks and hand_result.has_hands:
                hand_visualizer.draw_results(display_frame, hand_result)

            if show_face_mesh and face_result.has_face:
                face_visualizer.draw_results(display_frame, face_result)

            # 11. Render HUD
            cam_stats = cam_manager.get_stats()
            display_frame = draw_hud(
                frame=display_frame,
                cam_stats=cam_stats,
                hand_result=hand_result,
                face_result=face_result,
                smoothed_pred=smoothed_prediction,
                smoothed_expr=smoothed_expression,
                fused_token=fused_token,
                active_topic=context_manager.active_topic,
                active_sentence=sentence_engine.active_sentence,
                translated_text=last_translated_text,
                recent_dialogue=context_manager.get_recent_dialogue_formatted(3),
                tts_active=speech_player.config.enabled,
                tts_speaking=speech_player.is_speaking,
                target_lang=target_lang,
                mirror_mode=cam_manager.config.mirror,
                show_landmarks=show_landmarks,
                show_face_mesh=show_face_mesh,
                confidence_threshold=smoother.confidence_threshold,
                alphabet_mode=alphabet_spelling_mode,
                is_meeting_mode=is_meeting_mode,
                spelling_preview=spelling_assembler.current_word,
                spelling_suggestions=spelling_assembler.suggestions,
            )

            # 12. Display Frame
            cv2.imshow(window_name, display_frame)

            # 13. Window Close Event
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                pass

            # 14. Interactive Hotkeys
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                logger.info("User requested exit.")
                break
            elif key in (ord("m"), ord("M")):
                is_meeting_mode = not is_meeting_mode
                logger.info("Switched Meeting Mode: %s", "ENABLED" if is_meeting_mode else "DISABLED (ISL Mode)")
            elif key in (ord("a"), ord("A")):
                alphabet_spelling_mode = not alphabet_spelling_mode
                spelling_assembler.reset()
                logger.info("Switched mode: %s", "A-Z Finger-Spelling (MNIST)" if alphabet_spelling_mode else "Sign Words")
            elif key in (ord("1"),):
                trigger_quick_meeting_action("AGREE")
            elif key in (ord("2"),):
                trigger_quick_meeting_action("QUESTION")
            elif key in (ord("3"),):
                trigger_quick_meeting_action("REPEAT")
            elif key in (ord("4"),):
                trigger_quick_meeting_action("NEXT_TOPIC")
            elif key in (ord("5"),):
                trigger_quick_meeting_action("SHARE_SCREEN")
            elif key in (ord("6"),):
                trigger_quick_meeting_action("GREAT_IDEA")
            elif key in (ord("7"),):
                trigger_quick_meeting_action("FINISH_MEETING")
            elif key in (ord("8"),):
                trigger_quick_meeting_action("CAN_YOU_HEAR_ME")
            elif key in (ord("c"), ord("C")):
                sentence_engine.clear_sentence()
                spelling_assembler.reset()
                fusion_engine.reset()
                last_translated_text = ""
            elif key in (ord("u"), ord("U"), 8):  # 8 is Backspace
                if alphabet_spelling_mode:
                    spelling_assembler.backspace()
                else:
                    sentence_engine.undo_last_word()
            elif key in (13, 32):  # 13 is Enter, 32 is Space
                if alphabet_spelling_mode and spelling_assembler.current_word:
                    w = spelling_assembler.commit_word()
                    if w:
                        sentence_engine.process_prediction(label=w, confidence=0.95, is_recognized=True)
                else:
                    committed = sentence_engine.commit_sentence()
                    if committed:
                        final_trans = translator.translate(committed.raw_glosses, target_language=target_lang)
                        speak_text = final_trans.translated_text or committed.formatted_text
                        context_manager.add_signer_turn(
                            text=speak_text,
                            intent=fused_token.intent_label,
                            glosses=committed.raw_glosses,
                        )
                        if speak_text:
                            speech_player.speak(speak_text)
                    fusion_engine.reset()
                    last_translated_text = ""
            elif key in (ord("v"), ord("V")):
                speech_player.config.enabled = not speech_player.config.enabled
                logger.info("TTS Voice output: %s", "ENABLED" if speech_player.config.enabled else "MUTED")
            elif key in (ord("h"), ord("H")):
                target_lang = TargetLanguage.HINDI if target_lang == TargetLanguage.ENGLISH else TargetLanguage.ENGLISH
                logger.info("Target translation language switched to: %s", target_lang.value)
            elif key in (ord("p"), ord("P")):
                context_manager.add_partner_turn("Would you like some water?")
                logger.info("Simulated partner turn: 'Would you like some water?'")
            elif key in (ord("l"), ord("L")):
                show_landmarks = not show_landmarks
            elif key in (ord("f"), ord("F")):
                show_face_mesh = not show_face_mesh
            elif key in (ord("m"), ord("M")):
                cam_manager.config.mirror = not cam_manager.config.mirror
            elif key in (ord("t"), ord("T")):
                curr = smoother.confidence_threshold
                next_idx = (threshold_presets.index(curr) + 1) % len(threshold_presets) if curr in threshold_presets else 0
                new_thresh = threshold_presets[next_idx]
                smoother.confidence_threshold = new_thresh
                classifier.min_confidence = new_thresh
                logger.info("Confidence threshold updated to: %.2f", new_thresh)
            elif key in (ord("s"), ord("S")):
                timestamp_str = time.strftime("%Y%m%d_%H%M%S")
                snapshot_file = snapshot_dir / f"snapshot_{timestamp_str}.png"
                cv2.imwrite(str(snapshot_file), display_frame)
                logger.info("Snapshot saved: %s", snapshot_file)

        return 0

    except CameraUnavailableError as e:
        logger.error("Camera Hardware Error: %s", e)
        return 1
    except Exception as e:
        logger.exception("Unexpected error in main application loop: %s", e)
        return 1
    finally:
        logger.info("Cleaning up resources...")
        speech_player.stop()
        hand_detector.close()
        face_detector.close()
        cam_manager.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        logger.info("Samvaad application closed cleanly.")


run_pipeline = main

if __name__ == "__main__":
    sys.exit(main())
