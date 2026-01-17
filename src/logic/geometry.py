"""Geometric utilities for line crossing detection."""

from typing import Tuple, Optional
import numpy as np


Point = Tuple[float, float]
Line = Tuple[Point, Point]


def cross_product_2d(v1: Tuple[float, float], v2: Tuple[float, float]) -> float:
    """
    Compute 2D cross product (z-component of 3D cross product).

    Args:
        v1: First vector (x, y)
        v2: Second vector (x, y)

    Returns:
        Cross product value (positive = v2 is counter-clockwise from v1)
    """
    return v1[0] * v2[1] - v1[1] * v2[0]


def subtract_points(p1: Point, p2: Point) -> Tuple[float, float]:
    """Subtract two points: p1 - p2."""
    return (p1[0] - p2[0], p1[1] - p2[1])


def ccw(a: Point, b: Point, c: Point) -> int:
    """
    Check if three points are in counter-clockwise order.

    Args:
        a, b, c: Three points

    Returns:
        1 if counter-clockwise, -1 if clockwise, 0 if collinear
    """
    val = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if val > 0:
        return 1   # Counter-clockwise
    elif val < 0:
        return -1  # Clockwise
    return 0       # Collinear


def segments_intersect(
    line1_start: Point,
    line1_end: Point,
    line2_start: Point,
    line2_end: Point
) -> bool:
    """
    Check if two line segments intersect.

    Uses the cross product method to determine if segments cross.

    Args:
        line1_start: Start point of first segment
        line1_end: End point of first segment
        line2_start: Start point of second segment
        line2_end: End point of second segment

    Returns:
        True if segments intersect, False otherwise
    """
    d1 = ccw(line2_start, line2_end, line1_start)
    d2 = ccw(line2_start, line2_end, line1_end)
    d3 = ccw(line1_start, line1_end, line2_start)
    d4 = ccw(line1_start, line1_end, line2_end)

    # Standard intersection case
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True

    # Collinear cases (on segment boundary)
    if d1 == 0 and on_segment(line2_start, line1_start, line2_end):
        return True
    if d2 == 0 and on_segment(line2_start, line1_end, line2_end):
        return True
    if d3 == 0 and on_segment(line1_start, line2_start, line1_end):
        return True
    if d4 == 0 and on_segment(line1_start, line2_end, line1_end):
        return True

    return False


def on_segment(p: Point, q: Point, r: Point) -> bool:
    """
    Check if point q lies on segment pr.

    Args:
        p, r: Endpoints of segment
        q: Point to check

    Returns:
        True if q is on segment pr
    """
    return (min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and
            min(p[1], r[1]) <= q[1] <= max(p[1], r[1]))


def get_intersection_point(
    line1_start: Point,
    line1_end: Point,
    line2_start: Point,
    line2_end: Point
) -> Optional[Point]:
    """
    Get intersection point of two line segments.

    Args:
        line1_start: Start point of first segment
        line1_end: End point of first segment
        line2_start: Start point of second segment
        line2_end: End point of second segment

    Returns:
        Intersection point (x, y) or None if no intersection
    """
    x1, y1 = line1_start
    x2, y2 = line1_end
    x3, y3 = line2_start
    x4, y4 = line2_end

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

    if abs(denom) < 1e-10:
        return None  # Lines are parallel

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

    # Check if intersection is within both segments
    if 0 <= t <= 1 and 0 <= u <= 1:
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        return (x, y)

    return None


def point_to_line_distance(point: Point, line_start: Point, line_end: Point) -> float:
    """
    Compute perpendicular distance from point to line segment.

    Args:
        point: The point
        line_start: Start of line segment
        line_end: End of line segment

    Returns:
        Shortest distance from point to line
    """
    x0, y0 = point
    x1, y1 = line_start
    x2, y2 = line_end

    # Line segment length squared
    l2 = (x2 - x1) ** 2 + (y2 - y1) ** 2

    if l2 == 0:
        # Line segment is a point
        return np.sqrt((x0 - x1) ** 2 + (y0 - y1) ** 2)

    # Project point onto line
    t = max(0, min(1, ((x0 - x1) * (x2 - x1) + (y0 - y1) * (y2 - y1)) / l2))

    # Closest point on segment
    proj_x = x1 + t * (x2 - x1)
    proj_y = y1 + t * (y2 - y1)

    return np.sqrt((x0 - proj_x) ** 2 + (y0 - proj_y) ** 2)


def get_crossing_direction(
    prev_point: Point,
    curr_point: Point,
    line_start: Point,
    line_end: Point
) -> Optional[str]:
    """
    Determine crossing direction relative to a line.

    Uses cross product to determine which side of the line the movement goes.

    Args:
        prev_point: Previous position
        curr_point: Current position
        line_start: Line start point
        line_end: Line end point

    Returns:
        'positive' if crossing from left to right of line vector,
        'negative' if crossing from right to left,
        None if no crossing
    """
    # Check if the movement segment crosses the line
    if not segments_intersect(prev_point, curr_point, line_start, line_end):
        return None

    # Line direction vector
    line_vec = subtract_points(line_end, line_start)

    # Movement vector
    move_vec = subtract_points(curr_point, prev_point)

    # Cross product determines direction
    cross = cross_product_2d(line_vec, move_vec)

    if cross > 0:
        return 'positive'  # Crossing from right to left of line direction
    elif cross < 0:
        return 'negative'  # Crossing from left to right of line direction

    return None


def get_line_normal(line_start: Point, line_end: Point) -> Tuple[float, float]:
    """
    Get the normal vector pointing "inward" (perpendicular to line).

    Args:
        line_start: Line start point
        line_end: Line end point

    Returns:
        Normalized normal vector (pointing to the left of line direction)
    """
    dx = line_end[0] - line_start[0]
    dy = line_end[1] - line_start[1]

    # Perpendicular vector (rotate 90 degrees counter-clockwise)
    nx, ny = -dy, dx

    # Normalize
    length = np.sqrt(nx ** 2 + ny ** 2)
    if length > 0:
        nx /= length
        ny /= length

    return (nx, ny)


def point_side_of_line(point: Point, line_start: Point, line_end: Point) -> int:
    """
    Determine which side of a line a point is on.

    Args:
        point: Point to check
        line_start: Line start point
        line_end: Line end point

    Returns:
        1 if point is on left side (positive side)
        -1 if point is on right side (negative side)
        0 if point is on the line
    """
    val = ((line_end[0] - line_start[0]) * (point[1] - line_start[1]) -
           (line_end[1] - line_start[1]) * (point[0] - line_start[0]))

    if val > 0:
        return 1   # Left side
    elif val < 0:
        return -1  # Right side
    return 0       # On line
