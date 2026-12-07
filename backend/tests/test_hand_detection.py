"""
Unit and Integration Tests for Samvaad Hand Detection Module (Phase 2).
"""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from backend.config.settings import HandDetectionSettings
from backend.hand_detection.models import (
    HandLandmarkIndex,
    LandmarkPoint,
    HandData,
    HandDetectionResult,
    HAND_CONNECTIONS,
)
from backend.hand_detection.detector import HandDetector
from backend.hand_detection.visualizer import HandVisualizer
from backend.face_detection.models import FaceDetectionResult
from backend.expression_recognition.models import SmoothedExpression, FacialExpression
from backend.gesture_recognition.models import SmoothedPrediction
from backend.multimodal_fusion.models import FusedSemanticToken
from backend.conversation.models import ConversationTopic
from backend.translation.models import TargetLanguage
from backend.sentence_formation.models import Sentence
from backend.main import draw_hud


def create_dummy_landmarks(count: int = 21) -> list[LandmarkPoint]:
    """Helper to create standard list of 21 test landmark points."""
    return [
        LandmarkPoint(
            x=float(i) / float(count),
            y=float(i * 2) / float(count * 2),
            z=-0.05 * float(i),
        )
        for i in range(count)
    ]


class TestHandDataModels:
    """Test landmark point, hand data, and detection result models."""

    def test_landmark_point_to_pixel(self):
        lm = LandmarkPoint(x=0.5, y=0.25, z=0.0)
        px, py = lm.to_pixel(image_width=1280, image_height=720)
        assert px == 640
        assert py == 180

    def test_landmark_point_clamping(self):
        lm = LandmarkPoint(x=1.5, y=-0.5, z=0.0)
        px, py = lm.to_pixel(image_width=640, image_height=480)
        assert px == 639
        assert py == 0

    def test_hand_data_properties_and_numpy(self):
        landmarks = create_dummy_landmarks(21)
        hand = HandData(handedness="Right", confidence=0.96, landmarks=landmarks)

        assert hand.handedness == "Right"
        assert hand.confidence == 0.96
        assert hand.wrist == landmarks[0]
        assert hand.thumb_tip == landmarks[4]
        assert hand.index_tip == landmarks[8]
        assert hand.middle_tip == landmarks[12]
        assert hand.ring_tip == landmarks[16]
        assert hand.pinky_tip == landmarks[20]

        np_arr = hand.to_numpy()
        assert np_arr.shape == (21, 3)
        assert np_arr.dtype == np.float32

        d = hand.to_dict()
        assert d["handedness"] == "Right"
        assert d["confidence"] == 0.96
        assert len(d["landmarks"]) == 21

    def test_hand_detection_result_helpers(self):
        landmarks = create_dummy_landmarks(21)
        hand_left = HandData(handedness="Left", confidence=0.92, landmarks=landmarks)
        hand_right = HandData(handedness="Right", confidence=0.97, landmarks=landmarks)

        result_empty = HandDetectionResult(hands=[])
        assert result_empty.detected_count == 0
        assert result_empty.has_hands is False
        assert result_empty.get_hand_by_label("Left") is None

        result_two = HandDetectionResult(hands=[hand_left, hand_right], inference_time_ms=12.4)
        assert result_two.detected_count == 2
        assert result_two.has_hands is True
        assert result_two.get_hand_by_label("Left") == hand_left
        assert result_two.get_hand_by_label("Right") == hand_right
        assert result_two.get_hand_by_label("NonExistent") is None


class TestHandDetector:
    """Test HandDetector processing and lifecycle."""

    def test_detector_initialization(self):
        config = HandDetectionSettings(max_num_hands=2, min_detection_confidence=0.7)
        detector = HandDetector(config)
        assert detector.config.max_num_hands == 2
        assert detector.config.min_detection_confidence == 0.7
        detector.close()

    def test_process_empty_or_none_frame(self):
        with HandDetector() as detector:
            res1 = detector.process(None)
            assert res1.detected_count == 0
            assert res1.has_hands is False

            empty_frame = np.zeros((0, 0, 3), dtype=np.uint8)
            res2 = detector.process(empty_frame)
            assert res2.detected_count == 0

    def test_process_black_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandDetector() as detector:
            result = detector.process(frame)
            assert isinstance(result, HandDetectionResult)
            assert result.detected_count == 0
            assert result.inference_time_ms >= 0.0

    @patch("backend.hand_detection.detector.vision.HandLandmarker.create_from_options")
    def test_mocked_hand_detection(self, mock_create_options):
        mock_instance = MagicMock()
        mock_create_options.return_value = mock_instance

        mock_raw_lm = [MagicMock(x=0.05 * i, y=0.05 * i, z=-0.01 * i, visibility=0.99) for i in range(21)]
        mock_category = MagicMock()
        mock_category.category_name = "Right"
        mock_category.display_name = "Right"
        mock_category.score = 0.95

        mock_mp_results = MagicMock()
        mock_mp_results.hand_landmarks = [mock_raw_lm]
        mock_mp_results.handedness = [[mock_category]]
        mock_instance.detect.return_value = mock_mp_results

        detector = HandDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.process(frame)

        assert result.detected_count == 1
        assert result.hands[0].handedness == "Right"
        assert result.hands[0].confidence == 0.95
        assert len(result.hands[0].landmarks) == 21

        detector.close()


class TestHandVisualizer:
    """Test hand visualizer and skeleton drawing."""

    def test_visualizer_draw_results(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        landmarks = create_dummy_landmarks(21)
        hand_left = HandData(handedness="Left", confidence=0.91, landmarks=landmarks)
        hand_right = HandData(handedness="Right", confidence=0.98, landmarks=landmarks)
        result = HandDetectionResult(hands=[hand_left, hand_right])

        vis = HandVisualizer()
        annotated = vis.draw_results(frame, result)
        assert annotated is not None
        assert annotated.shape == (720, 1280, 3)

    def test_visualizer_empty_results(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = HandDetectionResult(hands=[])
        vis = HandVisualizer()
        annotated = vis.draw_results(frame, result)
        assert annotated.shape == (720, 1280, 3)


class TestMainHUDIntegration:
    """Test updated main HUD rendering with hand detection stats, smoothed prediction, and sentence."""

    def test_draw_hud_with_hands(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cam_stats = {
            "current_fps": 30.0,
            "width": 1280,
            "height": 720,
            "camera_index": 0,
        }
        landmarks = create_dummy_landmarks(21)
        hand = HandData(handedness="Right", confidence=0.95, landmarks=landmarks)
        hand_result = HandDetectionResult(hands=[hand], inference_time_ms=8.5)
        face_result = FaceDetectionResult(faces=[], inference_time_ms=5.2)
        smoothed = SmoothedPrediction(
            stable_label="YES",
            stable_confidence=0.88,
            stability_ratio=1.0,
            is_stable=True,
            instant_label="YES",
            instant_confidence=0.88,
        )
        smoothed_expr = SmoothedExpression(
            stable_expression=FacialExpression.NEUTRAL,
            stable_confidence=0.95,
            cautious_description="Neutral",
        )
        fused = FusedSemanticToken(
            sign_gloss="YES",
            expression=FacialExpression.NEUTRAL,
            sign_confidence=0.88,
            expression_confidence=0.95,
            fused_text="Yes",
            intent_label="SIGN_YES",
        )
        sent = Sentence(formatted_text="Yes please.")

        hud_frame = draw_hud(
            frame=frame,
            cam_stats=cam_stats,
            hand_result=hand_result,
            face_result=face_result,
            smoothed_pred=smoothed,
            smoothed_expr=smoothed_expr,
            fused_token=fused,
            active_topic=ConversationTopic.NEEDS_REQUEST,
            active_sentence=sent,
            translated_text="Yes, that is correct.",
            recent_dialogue=["[Signer]: Yes please."],
            tts_active=True,
            tts_speaking=False,
            target_lang=TargetLanguage.ENGLISH,
            mirror_mode=True,
            show_landmarks=True,
            show_face_mesh=True,
            confidence_threshold=0.70,
        )

        assert hud_frame is not None
        assert hud_frame.shape == (720, 1280, 3)
