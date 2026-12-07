"""
Unit and Integration Tests for Samvaad Camera Module.
"""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from backend.config.settings import CameraSettings, Settings
from backend.camera.camera import CameraManager
from backend.camera.exceptions import (
    CameraError,
    CameraUnavailableError,
    CameraReadError,
    CameraDisconnectedError,
    CameraConfigurationError,
)
from backend.hand_detection.models import HandDetectionResult
from backend.face_detection.models import FaceDetectionResult
from backend.expression_recognition.models import SmoothedExpression, FacialExpression
from backend.gesture_recognition.models import SmoothedPrediction
from backend.multimodal_fusion.models import FusedSemanticToken, SemanticMood, UrgencyLevel
from backend.conversation.models import ConversationTopic
from backend.translation.models import TargetLanguage
from backend.sentence_formation.models import Sentence
from backend.main import draw_hud


class TestCameraSettings:
    """Test camera configuration dataclasses and defaults."""

    def test_default_settings(self):
        config = CameraSettings()
        assert config.camera_index == 0
        assert config.width == 1280
        assert config.height == 720
        assert config.fps == 30
        assert config.mirror is True

    def test_custom_settings(self):
        config = CameraSettings(
            camera_index=1,
            width=1920,
            height=1080,
            fps=60,
            mirror=False,
        )
        assert config.camera_index == 1
        assert config.width == 1920
        assert config.height == 1080
        assert config.fps == 60
        assert config.mirror is False


class TestCameraExceptions:
    """Test domain-specific camera exceptions."""

    def test_camera_error_string_representation(self):
        err = CameraUnavailableError("Device not found", camera_index=2)
        assert str(err) == "[Camera Index 2] Device not found"
        assert err.camera_index == 2

    def test_camera_error_without_index(self):
        err = CameraError("Generic failure")
        assert str(err) == "Generic failure"


class TestCameraManagerLifecycle:
    """Test CameraManager with mocked VideoCapture."""

    def test_invalid_camera_index(self):
        config = CameraSettings(camera_index=-1)
        manager = CameraManager(config)
        with pytest.raises(CameraConfigurationError):
            manager.start()

    @patch("backend.camera.camera.cv2.VideoCapture")
    def test_start_success(self, mock_cv_capture):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: 1280 if prop == 3 else 720 if prop == 4 else 30.0
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mock_cap.read.return_value = (True, dummy_frame)
        mock_cv_capture.return_value = mock_cap

        manager = CameraManager(CameraSettings(camera_index=0))
        manager.start()

        assert manager.is_running is True
        assert manager.resolution == (1280, 720)
        assert manager.frame_count == 1

        manager.release()
        assert manager.is_running is False
        mock_cap.release.assert_called_once()

    @patch("backend.camera.camera.cv2.VideoCapture")
    def test_camera_unavailable_raises_error(self, mock_cv_capture):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_cv_capture.return_value = mock_cap

        manager = CameraManager(CameraSettings(camera_index=0))
        with pytest.raises(CameraUnavailableError):
            manager.start()

        assert manager.is_running is False

    @patch("backend.camera.camera.cv2.VideoCapture")
    def test_read_frame_success_and_mirror(self, mock_cv_capture):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: 640 if prop == 3 else 480 if prop == 4 else 30.0
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_frame[10, 10] = [100, 150, 200]
        mock_cap.read.return_value = (True, dummy_frame)
        mock_cv_capture.return_value = mock_cap

        manager = CameraManager(CameraSettings(camera_index=0, mirror=True))
        manager.start()

        frame = manager.read_frame()
        assert frame is not None
        assert frame.shape == (480, 640, 3)
        assert manager.frame_count == 2

        stats = manager.get_stats()
        assert stats["frame_count"] == 2
        assert stats["is_running"] is True
        assert stats["mirror_mode"] is True

        manager.release()

    @patch("backend.camera.camera.cv2.VideoCapture")
    def test_read_frame_on_stopped_camera_raises(self, mock_cv_capture):
        manager = CameraManager()
        with pytest.raises(CameraReadError):
            manager.read_frame()

    @patch("backend.camera.camera.cv2.VideoCapture")
    def test_context_manager(self, mock_cv_capture):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap.read.return_value = (True, dummy_frame)
        mock_cv_capture.return_value = mock_cap

        with CameraManager(CameraSettings(camera_index=0)) as manager:
            assert manager.is_running is True

        assert manager.is_running is False
        mock_cap.release.assert_called_once()


class TestHUDDrawing:
    """Test HUD diagnostic rendering."""

    def test_draw_hud_renders_without_error(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cam_stats = {
            "camera_index": 0,
            "current_fps": 29.8,
            "frame_count": 142,
            "width": 1280,
            "height": 720,
        }
        hand_result = HandDetectionResult(hands=[], inference_time_ms=5.0)
        face_result = FaceDetectionResult(faces=[], inference_time_ms=6.0)
        smoothed = SmoothedPrediction(
            stable_label="HELLO",
            stable_confidence=0.92,
            stability_ratio=1.0,
            is_stable=True,
            instant_label="HELLO",
            instant_confidence=0.92,
        )
        smoothed_expr = SmoothedExpression(
            stable_expression=FacialExpression.NEUTRAL,
            stable_confidence=0.95,
            cautious_description="Neutral",
            stability_ratio=1.0,
        )
        fused = FusedSemanticToken(
            sign_gloss="HELLO",
            expression=FacialExpression.NEUTRAL,
            sign_confidence=0.92,
            expression_confidence=0.95,
            fused_text="Hello",
            intent_label="SIGN_HELLO",
        )
        sent = Sentence(formatted_text="Hello world.")
        annotated = draw_hud(
            frame=frame,
            cam_stats=cam_stats,
            hand_result=hand_result,
            face_result=face_result,
            smoothed_pred=smoothed,
            smoothed_expr=smoothed_expr,
            fused_token=fused,
            active_topic=ConversationTopic.GREETING,
            active_sentence=sent,
            translated_text="Hello, nice to meet you.",
            recent_dialogue=["[Signer]: Hello world."],
            tts_active=True,
            tts_speaking=False,
            target_lang=TargetLanguage.ENGLISH,
            mirror_mode=True,
            show_landmarks=True,
            show_face_mesh=True,
            confidence_threshold=0.70,
        )
        assert annotated is not None
        assert annotated.shape == (720, 1280, 3)
