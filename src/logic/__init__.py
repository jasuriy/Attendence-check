"""Logic module for line crossing detection."""

from src.logic.geometry import (
    segments_intersect,
    get_intersection_point,
    point_side_of_line,
    get_crossing_direction,
    point_to_line_distance,
    cross_product_2d,
    Point,
    Line
)
from src.logic.line_crossing import (
    LineCrossingDetector,
    CrossingEvent,
    Direction
)

__all__ = [
    "segments_intersect",
    "get_intersection_point",
    "point_side_of_line",
    "get_crossing_direction",
    "point_to_line_distance",
    "cross_product_2d",
    "Point",
    "Line",
    "LineCrossingDetector",
    "CrossingEvent",
    "Direction",
]
