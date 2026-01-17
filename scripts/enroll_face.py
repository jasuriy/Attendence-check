#!/usr/bin/env python
"""
Face Enrollment Script

Enrolls faces into the identity database from images or webcam capture.

Usage:
    # From image file:
    python scripts/enroll_face.py --name "John Doe" --image path/to/face.jpg
    
    # From webcam (captures best frame):
    python scripts/enroll_face.py --name "John Doe" --webcam
    
    # List all enrolled identities:
    python scripts/enroll_face.py --list
    
    # Remove an identity:
    python scripts/enroll_face.py --remove "John Doe"
"""

import sys
import argparse
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import cv2
import numpy as np
from typing import Optional, Tuple

from src.core.config import load_config
from src.core.logger import setup_logger, get_logger
from src.detection.face_detector import FaceDetector
from src.recognition.identity_db import IdentityDatabase


def capture_from_webcam(
    detector: FaceDetector,
    capture_frames: int = 30,
    display: bool = True
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Capture face from webcam with best-shot selection.
    
    Args:
        detector: FaceDetector instance
        capture_frames: Number of frames to capture for best selection
        display: Whether to show preview window
    
    Returns:
        Tuple of (face_image, embedding) or (None, None) if failed
    """
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return None, None
    
    print(f"Capturing {capture_frames} frames... Please look at the camera.")
    print("Press 'q' to stop early, 'c' to capture immediately.")
    
    best_face = None
    best_score = 0.0
    best_embedding = None
    best_frame = None
    
    frame_count = 0
    
    while frame_count < capture_frames:
        ret, frame = cap.read()
        if not ret:
            continue
        
        frame_count += 1
        
        # Detect faces
        faces = detector.detect(frame)
        
        # Draw on display frame
        display_frame = frame.copy()
        
        if faces:
            for face in faces:
                x1, y1, x2, y2 = map(int, face.bbox)
                
                # Calculate quality score
                area = (x2 - x1) * (y2 - y1)
                score = face.confidence * (area / 100000)  # Normalize area
                
                # Draw bounding box
                color = (0, 255, 0) if score > best_score else (0, 165, 255)
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    display_frame, 
                    f"Score: {score:.2f}", 
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    color, 
                    2
                )
                
                # Update best if better
                if score > best_score and face.embedding is not None:
                    best_score = score
                    best_face = face
                    best_embedding = face.embedding
                    best_frame = frame.copy()
        
        # Show progress
        cv2.putText(
            display_frame,
            f"Frame {frame_count}/{capture_frames}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        if best_score > 0:
            cv2.putText(
                display_frame,
                f"Best score: {best_score:.2f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
        
        if display:
            cv2.imshow("Face Enrollment", display_frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('c') and best_face is not None:
                break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if best_embedding is not None:
        return best_frame, best_embedding
    
    return None, None


def enroll_from_image(
    image_path: str,
    detector: FaceDetector
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Extract face embedding from an image file.
    
    Args:
        image_path: Path to image file
        detector: FaceDetector instance
    
    Returns:
        Tuple of (image, embedding) or (None, None) if failed
    """
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Could not load image: {image_path}")
        return None, None
    
    faces = detector.detect(image)
    
    if not faces:
        print("Error: No face detected in image")
        return None, None
    
    if len(faces) > 1:
        print(f"Warning: Multiple faces detected ({len(faces)}), using largest")
        # Select largest face
        faces.sort(key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]), reverse=True)
    
    face = faces[0]
    
    if face.embedding is None:
        print("Error: Could not extract face embedding")
        return None, None
    
    print(f"Face detected with confidence: {face.confidence:.2f}")
    return image, face.embedding


def main():
    parser = argparse.ArgumentParser(
        description="Enroll faces into the identity database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Action arguments (mutually exclusive)
    action_group = parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument(
        "--name", 
        type=str, 
        help="Name of person to enroll"
    )
    action_group.add_argument(
        "--list", 
        action="store_true", 
        help="List all enrolled identities"
    )
    action_group.add_argument(
        "--remove", 
        type=str, 
        metavar="NAME",
        help="Remove an identity from database"
    )
    
    # Source arguments
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--image", 
        type=str, 
        help="Path to face image"
    )
    source_group.add_argument(
        "--webcam", 
        action="store_true", 
        help="Capture from webcam"
    )
    
    # Optional arguments
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--metadata", 
        type=str, 
        nargs="*",
        help="Additional metadata as key=value pairs"
    )
    parser.add_argument(
        "--no-display", 
        action="store_true",
        help="Disable webcam preview"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    setup_logger(log_level="INFO")
    logger = get_logger(__name__)
    
    # Initialize identity database
    db = IdentityDatabase(db_path=config.face_recognition.identity_db_path)
    
    # Handle --list
    if args.list:
        identities = db.list_identities()
        if identities:
            print(f"\nEnrolled identities ({len(identities)}):")
            print("-" * 40)
            for name in identities:
                info = db.get_identity(name)
                created = info.get('created_at', 'Unknown')[:10] if info else 'Unknown'
                print(f"  - {name} (enrolled: {created})")
        else:
            print("\nNo identities enrolled yet.")
        return
    
    # Handle --remove
    if args.remove:
        if args.remove in db:
            confirm = input(f"Remove '{args.remove}' from database? (y/N): ")
            if confirm.lower() == 'y':
                db.remove_identity(args.remove)
                print(f"Removed '{args.remove}' from database")
            else:
                print("Cancelled")
        else:
            print(f"Identity '{args.remove}' not found")
        return
    
    # Handle enrollment
    if args.name:
        if not args.image and not args.webcam:
            print("Error: Must specify --image or --webcam for enrollment")
            sys.exit(1)
        
        # Check if name already exists
        if args.name in db:
            confirm = input(f"'{args.name}' already exists. Update? (y/N): ")
            if confirm.lower() != 'y':
                print("Cancelled")
                return
        
        # Initialize face detector
        print("Loading face detector...")
        detector = FaceDetector(
            model_name=config.face_detection.model,
            detection_threshold=config.face_detection.detection_threshold,
            device=config.detection.device
        )
        
        # Get face embedding
        if args.webcam:
            image, embedding = capture_from_webcam(
                detector, 
                display=not args.no_display
            )
        else:
            image, embedding = enroll_from_image(args.image, detector)
        
        if embedding is None:
            print("Enrollment failed: Could not extract face embedding")
            sys.exit(1)
        
        # Parse metadata
        metadata = {}
        if args.metadata:
            for item in args.metadata:
                if '=' in item:
                    key, value = item.split('=', 1)
                    metadata[key] = value
        
        # Add to database
        success = db.add_identity(args.name, embedding, metadata)
        
        if success:
            print(f"\nSuccessfully enrolled: {args.name}")
            if metadata:
                print(f"Metadata: {metadata}")
            
            # Show confirmation image
            if image is not None and not args.no_display:
                # Draw success message
                cv2.putText(
                    image,
                    f"Enrolled: {args.name}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2
                )
                cv2.imshow("Enrollment Complete", image)
                print("\nPress any key to close...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        else:
            print("Enrollment failed")
            sys.exit(1)


if __name__ == "__main__":
    main()

