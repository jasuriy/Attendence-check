"""Custom exceptions for the entrance monitoring system."""


class EntranceMonitorError(Exception):
    """Base exception for all entrance monitor errors."""
    pass


class ConfigurationError(EntranceMonitorError):
    """Raised when there's a configuration issue."""
    pass


class VideoSourceError(EntranceMonitorError):
    """Raised when video source cannot be accessed."""
    pass


class ModelLoadError(EntranceMonitorError):
    """Raised when a model fails to load."""
    pass


class DetectionError(EntranceMonitorError):
    """Raised when detection fails."""
    pass


class TrackingError(EntranceMonitorError):
    """Raised when tracking fails."""
    pass


class DatabaseError(EntranceMonitorError):
    """Raised when database operations fail."""
    pass


class FaceRecognitionError(EntranceMonitorError):
    """Raised when face recognition fails."""
    pass
