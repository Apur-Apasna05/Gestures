"""Camera package for Samvaad."""

from .camera import CameraManager
from .exceptions import (
    CameraError,
    CameraUnavailableError,
    CameraReadError,
    CameraDisconnectedError,
    CameraConfigurationError,
)

__all__ = [
    "CameraManager",
    "CameraError",
    "CameraUnavailableError",
    "CameraReadError",
    "CameraDisconnectedError",
    "CameraConfigurationError",
]
