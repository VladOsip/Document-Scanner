"""Synthetic images whose correct answer is known by construction.

Everything is seeded and deterministic. Images are BGR uint8 like cv2.imread output.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from docscan.geometry import order_corners
from docscan.types import Quad

Image = NDArray[np.uint8]
Corners = Sequence[tuple[float, float]]

CANVAS = (640, 480)  # (width, height)
DEFAULT_CORNERS: Corners = ((130, 70), (500, 95), (530, 420), (105, 395))


@dataclass(frozen=True)
class SyntheticDocument:
    image: Image
    quad: Quad          # ground truth, ordered TL, TR, BR, BL
    texture: Image      # the flat document before warping


def make_texture(
    width: int = 300, height: int = 400, *, paper: int = 225, ink: int = 40, seed: int = 0
) -> Image:
    """A flat 'printed page': paper with lines of ink blocks standing in for text."""
    rng = np.random.default_rng(seed)
    page = np.full((height, width, 3), paper, dtype=np.uint8)
    margin = max(4, width // 12)
    line_height = max(3, height // 40)
    y = margin
    while y + line_height < height - margin:
        x = margin
        line_end = width - margin - int(rng.integers(0, max(1, width // 4)))
        while x < line_end:
            word = int(rng.integers(max(2, width // 30), max(3, width // 8)))
            x_end = min(x + word, line_end)
            cv2.rectangle(page, (x, y), (x_end, y + line_height - 1), (ink, ink, ink), -1)
            x = x_end + max(2, width // 40)
        y += 2 * line_height
    return page


def make_document(
    size: tuple[int, int] = CANVAS,
    corners: Corners = DEFAULT_CORNERS,
    *,
    texture: Image | None = None,
    background: int = 40,
    seed: int = 0,
) -> SyntheticDocument:
    """Warp a flat texture onto a plain background by a known homography."""
    tex = make_texture(seed=seed) if texture is None else texture
    th, tw = tex.shape[:2]
    src = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    dst = order_corners(np.asarray(corners, dtype=np.float32))
    homography = cv2.getPerspectiveTransform(src, dst)
    image = cv2.warpPerspective(
        tex, homography, size, flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(background,) * 3,
    )
    return SyntheticDocument(np.asarray(image, dtype=np.uint8), Quad(dst), tex)


def low_contrast_document(
    size: tuple[int, int] = CANVAS, corners: Corners = DEFAULT_CORNERS, *, seed: int = 0
) -> SyntheticDocument:
    """White paper on a white table: a deliberate failure case for Canny."""
    texture = make_texture(paper=228, ink=214, seed=seed)
    return make_document(size, corners, texture=texture, background=214, seed=seed)


def rotated_rectangle(
    center: tuple[float, float], width: float, height: float, degrees: float
) -> list[tuple[float, float]]:
    """Corners (TL, TR, BR, BL before rotation) of a rectangle rotated clockwise on screen."""
    cx, cy = center
    a = math.radians(degrees)
    cos, sin = math.cos(a), math.sin(a)
    half = [(-width / 2, -height / 2), (width / 2, -height / 2),
            (width / 2, height / 2), (-width / 2, height / 2)]
    return [(cx + x * cos - y * sin, cy + x * sin + y * cos) for x, y in half]


# --------------------------------------------------------------------------- degradations


def add_blur(image: Image, sigma: float) -> Image:
    return np.asarray(cv2.GaussianBlur(image, (0, 0), sigmaX=sigma), dtype=np.uint8)


def add_glare(image: Image, fraction: float, center: tuple[int, int] | None = None) -> Image:
    """Clip exactly round(fraction * pixels) pixels to 255, as a round blob around ``center``."""
    out = image.copy()
    h, w = out.shape[:2]
    cx, cy = center if center is not None else (w // 2, h // 2)
    yy, xx = np.mgrid[0:h, 0:w]
    distance = ((xx - cx) ** 2 + (yy - cy) ** 2).ravel()
    count = round(fraction * h * w)
    chosen = np.argsort(distance, kind="stable")[:count]
    flat = out.reshape(h * w, -1)
    flat[chosen] = 255
    return out


def add_shadow_gradient(image: Image, strength: float = 0.5) -> Image:
    """Darken linearly from right (unchanged) to left (multiplied by 1 - strength)."""
    w = image.shape[1]
    ramp = np.linspace(1.0 - strength, 1.0, w, dtype=np.float32)
    shape = (1, w, 1) if image.ndim == 3 else (1, w)
    return np.clip(image.astype(np.float32) * ramp.reshape(shape), 0, 255).astype(np.uint8)


def add_noise(image: Image, sigma: float = 8.0, seed: int = 0) -> Image:
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float32) + rng.normal(0.0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def occlude_corner(
    document: SyntheticDocument, corner: int = 0, fraction: float = 0.2, color: int = 40
) -> Image:
    """Paint a triangle of background over one corner (a folded or covered corner).

    The ground-truth quad is unchanged: the document still 'really' has that corner.
    """
    pts = document.quad.points
    c = pts[corner]
    prev_pt, next_pt = pts[(corner - 1) % 4], pts[(corner + 1) % 4]
    triangle = np.array(
        [c, c + fraction * (next_pt - c), c + fraction * (prev_pt - c)], dtype=np.float32
    )
    # Grow the triangle outward slightly so no paper sliver survives anti-aliasing.
    centroid = triangle.mean(axis=0)
    triangle = centroid + 1.15 * (triangle - centroid)
    out = document.image.copy()
    cv2.fillConvexPoly(out, np.round(triangle).astype(np.int32), (color,) * 3)
    return out


def blank(size: tuple[int, int] = CANVAS, value: int = 128) -> Image:
    w, h = size
    return np.full((h, w, 3), value, dtype=np.uint8)


def noise_image(size: tuple[int, int] = CANVAS, seed: int = 0) -> Image:
    w, h = size
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def max_corner_distance(a: Quad, b: Quad) -> float:
    return float(np.max(np.hypot(*(a.points - b.points).T)))
