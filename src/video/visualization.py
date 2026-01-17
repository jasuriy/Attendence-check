"""Visualization utilities for drawing annotations on frames."""

from typing import List, Tuple, Optional
import cv2
import numpy as np

from src.detection.person_detector import Detection


# Color palette for track IDs (BGR format)
COLORS = [
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
    (128, 0, 255),    # Purple
    (255, 128, 0),    # Orange
    (0, 128, 255),    # Light blue
    (128, 255, 0),    # Lime
]


def get_color(idx: int) -> Tuple[int, int, int]:
    """Get color for a given index."""
    return COLORS[idx % len(COLORS)]


def draw_detections(
    frame: np.ndarray,
    detections: List[Detection],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    show_confidence: bool = True
) -> np.ndarray:
    """
    Draw detection bounding boxes on frame.

    Args:
        frame: BGR image
        detections: List of Detection objects
        color: Box color in BGR
        thickness: Line thickness
        show_confidence: Whether to show confidence score

    Returns:
        Annotated frame
    """
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = map(int, det.bbox)

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        # Draw confidence
        if show_confidence:
            label = f"{det.confidence:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - h - 4), (x1 + w, y1), color, -1)
            cv2.putText(
                annotated, label, (x1, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )

    return annotated


def draw_tracks(
    frame: np.ndarray,
    tracks: List,
    thickness: int = 2,
    show_trail: bool = True,
    trail_length: int = 20
) -> np.ndarray:
    """
    Draw tracked objects with IDs and optional trails.

    Args:
        frame: BGR image
        tracks: List of track objects with id, bbox, centroid_history attributes
        thickness: Line thickness
        show_trail: Whether to draw movement trail
        trail_length: Maximum trail points to show

    Returns:
        Annotated frame
    """
    annotated = frame.copy()

    for track in tracks:
        track_id = track.id if hasattr(track, 'id') else track.track_id
        bbox = track.bbox if hasattr(track, 'bbox') else track.tlbr

        x1, y1, x2, y2 = map(int, bbox)
        color = get_color(track_id)

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        # Draw track ID
        label = f"ID:{track_id}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1 - h - 8), (x1 + w + 4, y1), color, -1)
        cv2.putText(
            annotated, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

        # Draw centroid
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        cv2.circle(annotated, (cx, cy), 4, color, -1)

        # Draw trail
        if show_trail and hasattr(track, 'centroid_history'):
            history = list(track.centroid_history)[-trail_length:]
            for i in range(1, len(history)):
                pt1 = tuple(map(int, history[i - 1]))
                pt2 = tuple(map(int, history[i]))
                # Fade trail color
                alpha = i / len(history)
                trail_color = tuple(int(c * alpha) for c in color)
                cv2.line(annotated, pt1, pt2, trail_color, max(1, thickness - 1))

    return annotated


def draw_line(
    frame: np.ndarray,
    start: Tuple[int, int],
    end: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 3,
    label: Optional[str] = None
) -> np.ndarray:
    """
    Draw crossing line on frame.

    Args:
        frame: BGR image
        start: Line start point (x, y)
        end: Line end point (x, y)
        color: Line color in BGR
        thickness: Line thickness
        label: Optional label for the line

    Returns:
        Annotated frame
    """
    annotated = frame.copy()

    cv2.line(annotated, start, end, color, thickness)

    # Draw endpoints
    cv2.circle(annotated, start, 6, color, -1)
    cv2.circle(annotated, end, 6, color, -1)

    if label:
        mid_x = (start[0] + end[0]) // 2
        mid_y = (start[1] + end[1]) // 2
        cv2.putText(
            annotated, label, (mid_x - 30, mid_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )

    return annotated


def draw_fps(
    frame: np.ndarray,
    fps: float,
    position: Tuple[int, int] = (10, 30)
) -> np.ndarray:
    """
    Draw FPS counter on frame.

    Args:
        frame: BGR image
        fps: Frames per second value
        position: Text position (x, y)

    Returns:
        Annotated frame
    """
    annotated = frame.copy()

    text = f"FPS: {fps:.1f}"
    cv2.putText(
        annotated, text, position,
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
    )

    return annotated


def draw_counts(
    frame: np.ndarray,
    count_in: int,
    count_out: int,
    position: Tuple[int, int] = (10, 70)
) -> np.ndarray:
    """
    Draw IN/OUT counts on frame.

    Args:
        frame: BGR image
        count_in: Number of entries
        count_out: Number of exits
        position: Text position (x, y)

    Returns:
        Annotated frame
    """
    annotated = frame.copy()

    cv2.putText(
        annotated, f"IN: {count_in}", position,
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
    )
    cv2.putText(
        annotated, f"OUT: {count_out}", (position[0], position[1] + 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
    )

    return annotated


def draw_event(
    frame: np.ndarray,
    text: str,
    duration_frames: int = 30,
    current_frame: int = 0
) -> np.ndarray:
    """
    Draw event notification on frame.

    Args:
        frame: BGR image
        text: Event text to display
        duration_frames: How many frames to show the event
        current_frame: Current frame in the duration

    Returns:
        Annotated frame
    """
    if current_frame >= duration_frames:
        return frame

    annotated = frame.copy()

    # Fade effect
    alpha = 1.0 - (current_frame / duration_frames)

    h, w = frame.shape[:2]
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)

    # Center position
    x = (w - text_w) // 2
    y = h // 4

    # Background with alpha
    overlay = annotated.copy()
    cv2.rectangle(
        overlay,
        (x - 10, y - text_h - 10),
        (x + text_w + 10, y + 10),
        (0, 0, 0), -1
    )
    cv2.addWeighted(overlay, alpha * 0.7, annotated, 1 - alpha * 0.7, 0, annotated)

    # Text
    color = (0, 255, 255)  # Yellow
    cv2.putText(
        annotated, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2
    )

    return annotated


class Visualizer:
    """Handles all visualization for the entrance monitor."""

    def __init__(
        self,
        show_tracks: bool = True,
        show_line: bool = True,
        show_fps: bool = True,
        line_start: Tuple[int, int] = (0, 0),
        line_end: Tuple[int, int] = (0, 0)
    ):
        """
        Initialize visualizer.

        Args:
            show_tracks: Whether to draw tracks
            show_line: Whether to draw crossing line
            show_fps: Whether to show FPS counter
            line_start: Crossing line start point
            line_end: Crossing line end point
        """
        self.show_tracks = show_tracks
        self.show_line = show_line
        self.show_fps = show_fps
        self.line_start = line_start
        self.line_end = line_end

        self.count_in = 0
        self.count_out = 0
        self._events = []  # List of (text, frame_counter)

    def update_line(self, start: Tuple[int, int], end: Tuple[int, int]) -> None:
        """Update crossing line coordinates."""
        self.line_start = start
        self.line_end = end

    def add_event(self, text: str, duration: int = 30) -> None:
        """Add event notification to display."""
        self._events.append([text, 0, duration])

    def update_counts(self, count_in: int, count_out: int) -> None:
        """Update IN/OUT counts."""
        self.count_in = count_in
        self.count_out = count_out

    def draw(
        self,
        frame: np.ndarray,
        detections: Optional[List[Detection]] = None,
        tracks: Optional[List] = None,
        fps: float = 0.0
    ) -> np.ndarray:
        """
        Draw all visualizations on frame.

        Args:
            frame: BGR image
            detections: Optional list of detections (drawn if no tracks)
            tracks: Optional list of tracks
            fps: Current FPS value

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        # Draw crossing line
        if self.show_line and self.line_start != self.line_end:
            annotated = draw_line(
                annotated, self.line_start, self.line_end,
                label="ENTRANCE"
            )

        # Draw tracks or detections
        if self.show_tracks and tracks:
            annotated = draw_tracks(annotated, tracks)
        elif detections:
            annotated = draw_detections(annotated, detections)

        # Draw FPS
        if self.show_fps and fps > 0:
            annotated = draw_fps(annotated, fps)

        # Draw counts
        annotated = draw_counts(annotated, self.count_in, self.count_out)

        # Draw events
        active_events = []
        for event in self._events:
            text, counter, duration = event
            annotated = draw_event(annotated, text, duration, counter)
            event[1] += 1
            if counter < duration:
                active_events.append(event)
        self._events = active_events

        return annotated
