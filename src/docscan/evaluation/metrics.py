"""Detection accuracy metrics. Polygon overlap, deliberately not bounding-box overlap."""

from __future__ import annotations

import math

import cv2
import numpy as np

from docscan.geometry import polygon_area
from docscan.types import Quad


def polygon_iou(a: Quad, b: Quad) -> float:
    """Intersection over union of two convex quadrilaterals."""
    area_a, area_b = polygon_area(a), polygon_area(b)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(
        a.points.astype(np.float32), b.points.astype(np.float32)
    )
    intersection = max(0.0, float(intersection))
    union = area_a + area_b - intersection
    return min(1.0, intersection / union) if union > 0 else 0.0


def mean_corner_error(a: Quad, b: Quad, image_shape: tuple[int, ...] | None = None) -> float:
    """Mean distance between matched corners (both quads ordered TL, TR, BR, BL).

    With ``image_shape`` the result is normalized by the image diagonal, so photos
    of different resolutions are comparable; without it, it is in pixels.
    """
    distances = np.hypot(*(a.points.astype(np.float64) - b.points.astype(np.float64)).T)
    error = float(distances.mean())
    if image_shape is None:
        return error
    height, width = image_shape[:2]
    return error / math.hypot(height, width)
