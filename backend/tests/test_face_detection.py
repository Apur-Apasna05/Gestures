"""
Unit and Integration Tests for Samvaad Face Detection and Non-Manual Marker Tracking (Phase 10).
"""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from backend.config.settings import FaceDetectionSettings
from backend.face_detection.models import (
    FaceLandmarkPoint,
    NonManualFeatures,
    FaceData,
    FaceDetectionResult,
)
from backend.face_detection.non_manual_markers import (
    extract_non_manual_features,
    INDEX_LEFT_EYEBROW_TOP,
    INDEX_RIGHT_EYEBROW_TOP,
    INDEX_LEFT_EYE_TOP,
    INDEX_RIGHT_EYE_TOP,
    INDEX_LIP_UPPER,
    INDEX_LIP_LOWER,
)
from backend.face_detection.detector import FaceDetector
from backend.face_detection.visualizer import FaceVisualizer


def create_dummy_face_landmarks(count: int = 478) -> list[FaceLandmarkPoint]:
    """Helper to generate 478 realistic test facial landmarks."""
    landmarks = []
    for i in range(count):
        # Generate points centered around face area
        x = 0.5 + 0.2 * np.sin(i * 0.1)
        y = 0.5 + 0.2 * np.cos(i * 0.1)
        z = -0.02 * (i % 10)
        landmarks.append(FaceLandmarkPoint(x=float(x), y=float(y), z=float(z)))
    return landmarks


class TestFaceDataModels:
    """Test face landmark points, features, and result containers."""

    def test_landmark_point_to_pixel(self):
        lm = FaceLandmarkPoint(x=0.5, y=0.5, z=0.0)
        px, py = lm.to_pixel(1280, 720)
        assert px == 640
        assert py == 360

    def test_non_manual_features_dict(self):
        feat = NonManualFeatures(
            left_eyebrow_elevation=0.35,
            eyebrows_raised=True,
            mouth_open_ratio=0.45,
            mouth_opened=True,
            head_yaw=15.2,
        )
        d = feat.to_dict()
        assert d["eyebrows_raised"] is True
        assert d["mouth_opened"] is True
        assert d["head_yaw"] == 15.2

    def test_face_data_properties_and_numpy(self):
        lms = create_dummy_face_landmarks(478)
        face = FaceData(landmarks=lms, confidence=0.98)
        assert face.landmark_count == 478
        np_arr = face.to_numpy()
        assert np_arr.shape == (478, 3)
        assert np_arr.dtype == np.float32

    def test_face_detection_result_helpers(self):
        result_empty = FaceDetectionResult(faces=[])
        assert result_empty.has_face is False
        assert result_empty.detected_count == 0
        assert result_empty.primary_face is None

        lms = create_dummy_face_landmarks(478)
        face = FaceData(landmarks=lms)
        result_with_face = FaceDetectionResult(faces=[face], inference_time_ms=7.5)
        assert result_with_face.has_face is True
        assert result_with_face.detected_count == 1
        assert result_with_face.primary_face == face


class TestNonManualMarkers:
    """Test geometric calculations for eyebrows, mouth, and head pose."""

    def test_eyebrow_raise_detection(self):
        lms = np.zeros((478, 3), dtype=np.float32)
        # Default eyes
        lms[33] = [0.35, 0.40, 0.0]  # Left eye outer
        lms[133] = [0.45, 0.40, 0.0]  # Left eye inner
        lms[INDEX_LEFT_EYE_TOP] = [0.40, 0.38, 0.0]

        # Case 1: Eyebrows normal (close to eye)
        lms[INDEX_LEFT_EYEBROW_TOP] = [0.40, 0.36, 0.0]  # dist = 0.02, eye_w = 0.10 => elev = 0.20
        feat_normal = extract_non_manual_features(lms, eyebrow_raise_threshold=0.28)
        assert feat_normal.eyebrows_raised is False

        # Case 2: Eyebrows raised high
        lms[INDEX_LEFT_EYEBROW_TOP] = [0.40, 0.32, 0.0]  # dist = 0.06, eye_w = 0.10 => elev = 0.60
        feat_raised = extract_non_manual_features(lms, eyebrow_raise_threshold=0.28)
        assert feat_raised.eyebrows_raised is True

    def test_mouth_open_detection(self):
        lms = np.zeros((478, 3), dtype=np.float32)
        lms[61] = [0.40, 0.70, 0.0]  # Mouth corner left
        lms[291] = [0.60, 0.70, 0.0]  # Mouth corner right -> width = 0.20

        # Closed mouth
        lms[INDEX_LIP_UPPER] = [0.50, 0.69, 0.0]
        lms[INDEX_LIP_LOWER] = [0.50, 0.71, 0.0]  # height = 0.02 => MAR = 0.10
        feat_closed = extract_non_manual_features(lms, mouth_open_threshold=0.35)
        assert feat_closed.mouth_opened is False

        # Open mouth
        lms[INDEX_LIP_UPPER] = [0.50, 0.65, 0.0]
        lms[INDEX_LIP_LOWER] = [0.50, 0.75, 0.0]  # height = 0.10 => MAR = 0.50
        feat_open = extract_non_manual_features(lms, mouth_open_threshold=0.35)
        assert feat_open.mouth_opened is True


class TestFaceDetector:
    """Test FaceDetector processing and lifecycle."""

    def test_detector_initialization(self):
        config = FaceDetectionSettings(max_num_faces=1, min_detection_confidence=0.6)
        detector = FaceDetector(config)
        assert detector.config.max_num_faces == 1
        detector.close()

    def test_process_empty_or_none_frame(self):
        with FaceDetector() as detector:
            res1 = detector.process(None)
            assert res1.detected_count == 0
            assert res1.has_face is False

            empty_frame = np.zeros((0, 0, 3), dtype=np.uint8)
            res2 = detector.process(empty_frame)
            assert res2.detected_count == 0

    def test_process_black_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with FaceDetector() as detector:
            result = detector.process(frame)
            assert isinstance(result, FaceDetectionResult)
            assert result.detected_count == 0

    @patch("backend.face_detection.detector.vision.FaceLandmarker.create_from_options")
    def test_mocked_face_detection(self, mock_create_options):
        mock_instance = MagicMock()
        mock_create_options.return_value = mock_instance

        mock_raw_lm = [MagicMock(x=0.5, y=0.5, z=0.0, visibility=0.99) for _ in range(478)]
        mock_mp_results = MagicMock()
        mock_mp_results.face_landmarks = [mock_raw_lm]
        mock_instance.detect.return_value = mock_mp_results

        detector = FaceDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.process(frame)

        assert result.detected_count == 1
        assert result.has_face is True
        assert len(result.faces[0].landmarks) == 478

        detector.close()


class TestFaceVisualizer:
    """Test FaceVisualizer canvas rendering."""

    def test_visualizer_draw_results(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        lms = create_dummy_face_landmarks(478)
        face = FaceData(landmarks=lms, features=NonManualFeatures(eyebrows_raised=True))
        result = FaceDetectionResult(faces=[face])

        vis = FaceVisualizer()
        annotated = vis.draw_results(frame, result)
        assert annotated is not None
        assert annotated.shape == (720, 1280, 3)

    def test_visualizer_empty_results(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = FaceDetectionResult(faces=[])
        vis = FaceVisualizer()
        annotated = vis.draw_results(frame, result)
        assert annotated.shape == (720, 1280, 3)
