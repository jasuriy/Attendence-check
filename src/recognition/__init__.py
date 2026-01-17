"""Recognition module for face detection and identity matching."""

from src.recognition.identity_db import IdentityDatabase
from src.recognition.face_recognizer import FaceRecognizer, RecognitionResult

__all__ = [
    "IdentityDatabase",
    "FaceRecognizer",
    "RecognitionResult",
]
