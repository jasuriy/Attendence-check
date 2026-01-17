"""Line crossing detection for entrance monitoring."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Set
from enum import Enum
import time

from src.logic.geometry import (
    segments_intersect,
    point_side_of_line,
    get_crossing_direction,
    Point
)
from src.tracking.byte_tracker import Track


class Direction(Enum):
    """Crossing direction enumeration."""
    IN = "IN"
    OUT = "OUT"


@dataclass
class CrossingEvent:
    """Represents a line crossing event."""
    track_id: int
    direction: Direction
    timestamp: float
    bbox: List[float]
    centroid: Tuple[float, float]
    confidence: float

    def __repr__(self) -> str:
        return f"CrossingEvent(track_id={self.track_id}, direction={self.direction.value}, time={self.timestamp:.2f})"


class LineCrossingDetector:
    """
    Detects when tracked persons cross a defined line.

    Uses centroid trajectory to detect line crossings and determine
    direction (IN/OUT) based on configuration.
    """

    # Maximum events to retain in memory to prevent unbounded growth
    MAX_EVENT_HISTORY = 1000

    def __init__(
        self,
        line_start: Tuple[int, int],
        line_end: Tuple[int, int],
        in_direction: str = "down",
        cooldown_frames: int = 60,
        min_trajectory_points: int = 2,
        max_event_history: int = 1000
    ):
        """
        Initialize line crossing detector.

        Args:
            line_start: Starting point of crossing line (x, y)
            line_end: Ending point of crossing line (x, y)
            in_direction: Direction considered as "IN" - one of:
                         "up", "down", "left", "right"
            cooldown_frames: Frames before same track can trigger again
            min_trajectory_points: Minimum trajectory points needed to detect crossing
            max_event_history: Maximum number of events to retain in memory
        """
        self.line_start = line_start
        self.line_end = line_end
        self.in_direction = in_direction.lower()
        self.cooldown_frames = cooldown_frames
        self.min_trajectory_points = min_trajectory_points
        self.max_event_history = max_event_history

        # Track cooldowns: {track_id: frames_remaining}
        self._cooldowns: Dict[int, int] = {}

        # Track last known side: {track_id: side} where side is 1, -1, or 0
        self._last_side: Dict[int, int] = {}

        # Crossing counts
        self.count_in = 0
        self.count_out = 0

        # Event history with bounded size (deque for O(1) append and auto-eviction)
        from collections import deque
        self._events: deque = deque(maxlen=max_event_history)

    def _get_in_out_from_sides(self, prev_side: int, curr_side: int) -> Optional[Direction]:
        """
        Determine IN/OUT direction based on side transition.

        The line divides space into two sides (positive/negative).
        Based on in_direction config, we determine which transition means IN.

        Args:
            prev_side: Previous side (-1, 0, or 1)
            curr_side: Current side (-1, 0, or 1)

        Returns:
            Direction.IN, Direction.OUT, or None if no valid crossing
        """
        if prev_side == curr_side or prev_side == 0 or curr_side == 0:
            return None

        # Transition from positive to negative side or vice versa
        # Map in_direction to expected side transition for "IN"
        #
        # For a horizontal line (y = const):
        #   - "down" means moving from above (y < line_y) to below (y > line_y)
        #   - "up" means moving from below to above
        #
        # For a vertical line (x = const):
        #   - "right" means moving from left (x < line_x) to right (x > line_x)
        #   - "left" means moving from right to left
        #
        # The side determination depends on line orientation.
        # For simplicity, we use cross product sign convention:
        #   positive side = left of line direction
        #   negative side = right of line direction

        # Determine line orientation
        dx = self.line_end[0] - self.line_start[0]
        dy = self.line_end[1] - self.line_start[1]

        is_horizontal = abs(dx) > abs(dy)

        if is_horizontal:
            # Line is mostly horizontal
            # If line goes left-to-right: positive side is above, negative is below
            # If line goes right-to-left: positive side is below, negative is above
            if dx > 0:  # Left to right
                if self.in_direction == "down":
                    # IN = moving from positive (above) to negative (below)
                    in_transition = (prev_side > 0 and curr_side < 0)
                elif self.in_direction == "up":
                    # IN = moving from negative (below) to positive (above)
                    in_transition = (prev_side < 0 and curr_side > 0)
                else:
                    in_transition = (prev_side > 0 and curr_side < 0)
            else:  # Right to left
                if self.in_direction == "down":
                    in_transition = (prev_side < 0 and curr_side > 0)
                elif self.in_direction == "up":
                    in_transition = (prev_side > 0 and curr_side < 0)
                else:
                    in_transition = (prev_side < 0 and curr_side > 0)
        else:
            # Line is mostly vertical
            # If line goes top-to-bottom: positive side is left, negative is right
            # If line goes bottom-to-top: positive side is right, negative is left
            if dy > 0:  # Top to bottom
                if self.in_direction == "right":
                    in_transition = (prev_side > 0 and curr_side < 0)
                elif self.in_direction == "left":
                    in_transition = (prev_side < 0 and curr_side > 0)
                else:
                    in_transition = (prev_side > 0 and curr_side < 0)
            else:  # Bottom to top
                if self.in_direction == "right":
                    in_transition = (prev_side < 0 and curr_side > 0)
                elif self.in_direction == "left":
                    in_transition = (prev_side > 0 and curr_side < 0)
                else:
                    in_transition = (prev_side < 0 and curr_side > 0)

        if in_transition:
            return Direction.IN
        else:
            return Direction.OUT

    def check_crossing(self, track: Track) -> Optional[CrossingEvent]:
        """
        Check if a track has crossed the line.

        Args:
            track: Track object with centroid_history

        Returns:
            CrossingEvent if crossing detected, None otherwise
        """
        track_id = track.track_id

        # Update cooldowns
        if track_id in self._cooldowns:
            self._cooldowns[track_id] -= 1
            if self._cooldowns[track_id] <= 0:
                del self._cooldowns[track_id]
            else:
                # Still in cooldown
                return None

        # Need at least 2 points for crossing detection
        if len(track.centroid_history) < self.min_trajectory_points:
            return None

        # Get recent trajectory points
        history = list(track.centroid_history)
        curr_point = history[-1]
        prev_point = history[-2]

        # Get current side of line
        curr_side = point_side_of_line(curr_point, self.line_start, self.line_end)

        # Get previous side (or initialize)
        if track_id not in self._last_side:
            self._last_side[track_id] = point_side_of_line(
                prev_point, self.line_start, self.line_end
            )

        prev_side = self._last_side[track_id]

        # Update last known side
        self._last_side[track_id] = curr_side

        # Check for crossing (side changed and segment intersects line)
        if prev_side != curr_side and prev_side != 0 and curr_side != 0:
            # Verify actual intersection
            if segments_intersect(prev_point, curr_point, self.line_start, self.line_end):
                # Determine direction
                direction = self._get_in_out_from_sides(prev_side, curr_side)

                if direction is not None:
                    # Set cooldown
                    self._cooldowns[track_id] = self.cooldown_frames

                    # Update counts
                    if direction == Direction.IN:
                        self.count_in += 1
                    else:
                        self.count_out += 1

                    # Create event
                    event = CrossingEvent(
                        track_id=track_id,
                        direction=direction,
                        timestamp=time.time(),
                        bbox=track.bbox.tolist(),
                        centroid=curr_point,
                        confidence=track.confidence
                    )

                    self._events.append(event)
                    return event

        return None

    def check_crossings(self, tracks: List[Track]) -> List[CrossingEvent]:
        """
        Check multiple tracks for line crossings.

        Args:
            tracks: List of Track objects

        Returns:
            List of CrossingEvent for all crossings detected
        """
        events = []
        for track in tracks:
            event = self.check_crossing(track)
            if event is not None:
                events.append(event)
        return events

    def update_line(
        self,
        line_start: Tuple[int, int],
        line_end: Tuple[int, int]
    ) -> None:
        """
        Update the crossing line coordinates.

        Args:
            line_start: New line start point
            line_end: New line end point
        """
        self.line_start = line_start
        self.line_end = line_end
        # Clear side tracking since line changed
        self._last_side.clear()

    def cleanup_stale_tracks(self, active_track_ids: Set[int]) -> None:
        """
        Remove tracking data for tracks that no longer exist.

        Args:
            active_track_ids: Set of currently active track IDs
        """
        stale_ids = set(self._last_side.keys()) - active_track_ids
        for track_id in stale_ids:
            del self._last_side[track_id]
            if track_id in self._cooldowns:
                del self._cooldowns[track_id]

    def get_counts(self) -> Tuple[int, int]:
        """Get current IN and OUT counts."""
        return self.count_in, self.count_out

    def reset_counts(self) -> None:
        """Reset crossing counts to zero."""
        self.count_in = 0
        self.count_out = 0

    def get_events(self, limit: Optional[int] = None) -> List[CrossingEvent]:
        """
        Get recent crossing events.

        Args:
            limit: Maximum number of events to return (most recent)

        Returns:
            List of CrossingEvent
        """
        events_list = list(self._events)
        if limit is None:
            return events_list
        return events_list[-limit:]

    def clear_events(self) -> None:
        """Clear event history."""
        self._events.clear()
