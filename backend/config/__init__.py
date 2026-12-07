"""Configuration module for Samvaad."""

from .settings import (
    CameraSettings,
    HandDetectionSettings,
    FaceDetectionSettings,
    ExpressionSettings,
    FusionSettings,
    ConversationSettings,
    TranslationSettings,
    TTSSettings,
    PreprocessingSettings,
    GestureModelSettings,
    DynamicModelSettings,
    SmoothingSettings,
    SentenceSettings,
    DisplaySettings,
    Settings,
)
from .vocabulary import (
    VocabularyConfig,
    DEFAULT_STATIC_VOCABULARY,
    DEFAULT_DYNAMIC_VOCABULARY,
    vocabulary_config,
)
from .logging_config import setup_logging

__all__ = [
    "CameraSettings",
    "HandDetectionSettings",
    "FaceDetectionSettings",
    "ExpressionSettings",
    "FusionSettings",
    "ConversationSettings",
    "TranslationSettings",
    "TTSSettings",
    "PreprocessingSettings",
    "GestureModelSettings",
    "DynamicModelSettings",
    "SmoothingSettings",
    "SentenceSettings",
    "DisplaySettings",
    "Settings",
    "VocabularyConfig",
    "DEFAULT_STATIC_VOCABULARY",
    "DEFAULT_DYNAMIC_VOCABULARY",
    "vocabulary_config",
    "setup_logging",
]
