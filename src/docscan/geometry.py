"""Pure geometry on quadrilaterals. numpy only: no OpenCV import, no state."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from docscan.types import Points, Quad


def order_corners(pts: ArrayLike) -> Points:
    """Return the 4 points ordered TL, TR, BR, BL, whatever order they came in.

    Points are sorted by angle around their centroid (clockwise on screen, because
    image y grows downward), then rotated so the point nearest the image origin is
    first. Unlike the sum/difference trick this stays correct for tilted documents.
    """
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if p.shape != (4, 2):
        raise ValueError(f"order_corners needs exactly 4 points, got shape {p.shape}")
    centroid = p.mean(axis=0)
    angles = np.arctan2(p[:, 1] - centroid[1], p[:, 0] - centroid[0])
    clockwise = p[np.argsort(angles, kind="stable")]
    first = int(np.argmin(np.hypot(clockwise[:, 0], clockwise[:, 1])))
    return np.asarray(np.roll(clockwise, -first, axis=0), dtype=np.float32)


def _edge(a: Points, b: Points) -> float:
    return float(np.hypot(*(a - b)))


def output_size(quad: Quad) -> tuple[int, int]:
    """(width, height) in pixels of the rectified output.

    Uses the longer of each pair of opposite edges, so the document's aspect ratio
    is preserved. Corners are pixel centers: an edge from x=0 to x=299 spans 300
    pixels, hence the +1.
    """
    tl, tr, br, bl = quad.points
    width = max(_edge(tl, tr), _edge(bl, br))
    height = max(_edge(tl, bl), _edge(tr, br))
    return round(width) + 1, round(height) + 1


def polygon_area(quad: Quad) -> float:
    """Unsigned area via the shoelace formula."""
    x = quad.points[:, 0].astype(np.float64)
    y = quad.points[:, 1].astype(np.float64)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def is_convex(quad: Quad, rel_tol: float = 1e-3) -> bool:
    """True if every turn has the same sign and none is (near) collinear."""
    p = quad.points.astype(np.float64)
    edges = np.roll(p, -1, axis=0) - p
    nxt = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
    scale = float(np.max(np.hypot(edges[:, 0], edges[:, 1])) ** 2)
    if scale == 0.0:
        return False
    if np.any(np.abs(cross) <= rel_tol * scale):
        return False
    return bool(np.all(cross > 0) or np.all(cross < 0))


def is_plausible(quad: Quad, image_shape: tuple[int, ...], min_area_ratio: float) -> bool:
    """The single definition of an acceptable detection: convex, non-degenerate,
    and covering at least ``min_area_ratio`` of the image."""
    if not np.all(np.isfinite(quad.points)):
        return False
    height, width = image_shape[:2]
    image_area = float(height * width)
    if image_area <= 0:
        return False
    if not is_convex(quad):
        return False
    return polygon_area(quad) / image_area >= min_area_ratio


def whole_image_quad(image_shape: tuple[int, ...]) -> Quad:
    """The quad covering the full image, corner pixel to corner pixel."""
    height, width = image_shape[:2]
    w, h = float(max(width - 1, 0)), float(max(height - 1, 0))
    return Quad(np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32))
