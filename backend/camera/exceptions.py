"""
Custom Camera Exceptions for Samvaad.

Provides explicit, informative error classes for all camera lifecycle failures.
"""


class CameraError(Exception):
    """Base exception for all camera-related errors."""

    def __init__(self, message: str, camera_index: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.camera_index = camera_index

    def __str__(self) -> str:
        if self.camera_index is not None:
            return f"[Camera Index {self.camera_index}] {self.message}"
        return self.message


class CameraUnavailableError(CameraError):
    """Raised when the specified camera device cannot be found, accessed, or opened."""
    pass


class CameraReadError(CameraError):
    """Raised when reading a frame from the active camera fails."""
    pass


class CameraDisconnectedError(CameraError):
    """Raised when a previously active camera gets disconnected or drops stream completely."""
    pass


class CameraConfigurationError(CameraError):
    """Raised when invalid resolution, FPS, or configuration parameters are provided."""
    pass
