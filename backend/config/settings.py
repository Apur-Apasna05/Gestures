"""
Centralized Configuration for Samvaad (SignBridge).

This module defines configuration classes using dataclasses with environment
variable overrides and type validation.
"""

import os
from dataclasses import dataclass, field


@dataclass
class CameraSettings:
    """Configuration parameters for the video capture device."""

    camera_index: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_CAMERA_INDEX", "0"))
    )
    width: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_FRAME_WIDTH", "1280"))
    )
    height: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_FRAME_HEIGHT", "720"))
    )
    fps: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_TARGET_FPS", "30"))
    )
    mirror: bool = field(
        default_factory=lambda: os.getenv("SAMVAAD_MIRROR_CAMERA", "true").lower() in ("true", "1", "yes")
    )
    auto_reconnect: bool = True
    max_reconnect_attempts: int = 3
    reconnect_delay_sec: float = 1.0


@dataclass
class HandDetectionSettings:
    """Configuration parameters for MediaPipe Hand Detection."""

    max_num_hands: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_MAX_HANDS", "2"))
    )
    min_detection_confidence: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_HAND_DETECTION_CONF", "0.25"))
    )
    min_tracking_confidence: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_HAND_TRACKING_CONF", "0.25"))
    )
    model_path: str = field(
        default_factory=lambda: os.getenv("SAMVAAD_HAND_MODEL_PATH", "models/hand_landmarker.task")
    )
    draw_landmarks: bool = True
    draw_connections: bool = True
    draw_handedness: bool = True


@dataclass
class FaceDetectionSettings:
    """Configuration parameters for MediaPipe Face Mesh & Non-Manual Marker Tracking."""

    enabled: bool = field(
        default_factory=lambda: os.getenv("SAMVAAD_FACE_DETECTION_ENABLED", "true").lower() in ("true", "1", "yes")
    )
    max_num_faces: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_MAX_FACES", "1"))
    )
    min_detection_confidence: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_FACE_DETECTION_CONF", "0.5"))
    )
    min_tracking_confidence: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_FACE_TRACKING_CONF", "0.5"))
    )
    model_path: str = field(
        default_factory=lambda: os.getenv("SAMVAAD_FACE_MODEL_PATH", "models/face_landmarker.task")
    )
    draw_face_mesh: bool = False
    draw_eyebrows: bool = False
    draw_lips: bool = False
    eyebrow_raise_threshold: float = 0.28
    mouth_open_threshold: float = 0.35


@dataclass
class ExpressionSettings:
    """Configuration parameters for Non-Manual Facial Expression Classification."""

    min_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_EXPRESSION_CONF_THRESH", "0.60"))
    )
    smoothing_window_size: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_EXPRESSION_WINDOW", "7"))
    )
    stability_threshold: float = 0.50
    eyebrow_raise_threshold: float = 0.28
    eyebrow_furrow_threshold: float = 0.22
    smile_threshold: float = 0.15
    mouth_open_threshold: float = 0.35
    head_turn_threshold_deg: float = 14.0
    head_nod_threshold_deg: float = 10.0


@dataclass
class FusionSettings:
    """Configuration parameters for Multimodal Sign + Expression Fusion Engine."""

    enable_fusion: bool = field(
        default_factory=lambda: os.getenv("SAMVAAD_FUSION_ENABLED", "true").lower() in ("true", "1", "yes")
    )
    interrogative_modifier_enabled: bool = True
    urgency_modifier_enabled: bool = True
    politeness_modifier_enabled: bool = True
    negation_modifier_enabled: bool = True
    min_fusion_confidence: float = 0.50


@dataclass
class ConversationSettings:
    """Configuration parameters for Conversation Context and Dialogue Memory."""

    max_history_turns: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_MAX_CONVERSATION_TURNS", "50"))
    )
    topic_timeout_sec: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_TOPIC_TIMEOUT_SEC", "45.0"))
    )
    disambiguation_enabled: bool = True
    auto_tag_topics: bool = True


@dataclass
class TranslationSettings:
    """Configuration parameters for Natural Language Generation and Translation."""

    target_language: str = field(
        default_factory=lambda: os.getenv("SAMVAAD_TARGET_LANGUAGE", "ENGLISH").upper()
    )
    enable_translation: bool = True
    style: str = "POLITE"  # "CASUAL", "POLITE", "FORMAL"
    preserve_punctuation: bool = True


@dataclass
class TTSSettings:
    """Configuration parameters for Text-to-Speech (TTS) Voice Synthesis."""

    enabled: bool = field(
        default_factory=lambda: os.getenv("SAMVAAD_TTS_ENABLED", "true").lower() in ("true", "1", "yes")
    )
    auto_speak: bool = field(
        default_factory=lambda: os.getenv("SAMVAAD_AUTO_SPEAK", "true").lower() in ("true", "1", "yes")
    )
    speech_rate: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_SPEECH_RATE", "175"))
    )
    volume: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_TTS_VOLUME", "0.90"))
    )
    voice_gender: str = "FEMALE"  # "FEMALE" or "MALE"


@dataclass
class PreprocessingSettings:
    """Configuration parameters for Landmark Preprocessing and Normalization."""

    normalize_translation: bool = True
    normalize_scale: bool = True
    include_z_axis: bool = True
    scale_epsilon: float = 1e-6
    canonical_two_hands: bool = True


@dataclass
class GestureModelSettings:
    """Configuration parameters for Static Gesture ML Models."""

    model_path: str = field(
        default_factory=lambda: os.getenv(
            "SAMVAAD_STATIC_MODEL_PATH", "models/gesture/static_gesture_model.joblib"
        )
    )
    model_type: str = field(
        default_factory=lambda: os.getenv("SAMVAAD_STATIC_MODEL_TYPE", "random_forest")
    )
    min_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_CONFIDENCE_THRESHOLD", "0.70"))
    )


@dataclass
class DynamicModelSettings:
    """Configuration parameters for Dynamic Sequence Recurrent Models (GRU/LSTM)."""

    model_path: str = field(
        default_factory=lambda: os.getenv(
            "SAMVAAD_DYNAMIC_MODEL_PATH", "models/dynamic_gesture/dynamic_gesture_model.pt"
        )
    )
    model_architecture: str = field(
        default_factory=lambda: os.getenv("SAMVAAD_DYNAMIC_ARCH", "gru")
    )
    sequence_length_frames: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_SEQUENCE_LENGTH", "30"))
    )
    hidden_dimension: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_DYNAMIC_HIDDEN_DIM", "128"))
    )
    num_layers: int = 2
    dropout: float = 0.2
    min_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_DYNAMIC_CONF_THRESHOLD", "0.70"))
    )
    min_motion_energy_threshold: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_MIN_MOTION_ENERGY", "0.08"))
    )


@dataclass
class SmoothingSettings:
    """Configuration parameters for Temporal Prediction Smoothing."""

    window_size: int = field(
        default_factory=lambda: int(os.getenv("SAMVAAD_SMOOTHING_WINDOW", "7"))
    )
    stability_threshold: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_STABILITY_THRESHOLD", "0.55"))
    )
    hand_absence_reset_frames: int = 4


@dataclass
class SentenceSettings:
    """Configuration parameters for Word Buffer and Sentence Formation Engine."""

    min_hold_duration_sec: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_MIN_HOLD_SEC", "0.35"))
    )
    word_pause_reset_sec: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_WORD_PAUSE_SEC", "0.20"))
    )
    sentence_timeout_sec: float = field(
        default_factory=lambda: float(os.getenv("SAMVAAD_SENTENCE_TIMEOUT_SEC", "2.0"))
    )
    max_sentence_words: int = 15
    auto_capitalize: bool = True
    auto_punctuate: bool = True


@dataclass
class DisplaySettings:
    """Configuration parameters for the preview display window."""

    window_name: str = "Samvaad — Multimodal Communication System"
    show_fps: bool = True
    show_overlay: bool = True
    overlay_color_primary: tuple[int, int, int] = (0, 255, 128)  # Bright Green/Cyan BGR
    overlay_color_secondary: tuple[int, int, int] = (255, 255, 255)  # White BGR
    overlay_color_warn: tuple[int, int, int] = (0, 165, 255)  # Orange BGR
    overlay_color_error: tuple[int, int, int] = (0, 0, 255)  # Red BGR


@dataclass
class Settings:
    """Master application configuration container."""

    app_name: str = "Samvaad"
    app_subtitle: str = "AI Multimodal Sign Language Communication System"
    phase: str = "Phase 15 — Text-to-Speech (TTS) Voice Synthesis"
    log_level: str = field(
        default_factory=lambda: os.getenv("SAMVAAD_LOG_LEVEL", "INFO").upper()
    )
    camera: CameraSettings = field(default_factory=CameraSettings)
    hand_detection: HandDetectionSettings = field(default_factory=HandDetectionSettings)
    face_detection: FaceDetectionSettings = field(default_factory=FaceDetectionSettings)
    expression: ExpressionSettings = field(default_factory=ExpressionSettings)
    fusion: FusionSettings = field(default_factory=FusionSettings)
    conversation: ConversationSettings = field(default_factory=ConversationSettings)
    translation: TranslationSettings = field(default_factory=TranslationSettings)
    tts: TTSSettings = field(default_factory=TTSSettings)
    preprocessing: PreprocessingSettings = field(default_factory=PreprocessingSettings)
    gesture_model: GestureModelSettings = field(default_factory=GestureModelSettings)
    dynamic_model: DynamicModelSettings = field(default_factory=DynamicModelSettings)
    smoothing: SmoothingSettings = field(default_factory=SmoothingSettings)
    sentence: SentenceSettings = field(default_factory=SentenceSettings)
    display: DisplaySettings = field(default_factory=DisplaySettings)


# Global default instance
settings = Settings()
