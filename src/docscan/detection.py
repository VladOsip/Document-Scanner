"""Finding the document's quadrilateral.

Two tiny interfaces:

* ``QuadDetector`` - one strategy that *proposes* a quad, or ``None``.
* ``DocumentLocator`` - something that always answers with a ``Detection``
  (in practice: ``DetectorChain``). This is what ``Scanner`` depends on.

Detectors only propose; ``DetectorChain`` alone decides what is acceptable,
using ``geometry.is_plausible``. A detector returns ``None`` when it finds
nothing and never raises for "not found".
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import ArrayLike, NDArray

from docscan.geometry import is_plausible, order_corners, whole_image_quad
from docscan.imaging import odd, to_gray
from docscan.types import WHOLE_IMAGE_STAGE, Detection, Image, Quad

MIN_SIDE = 16
"""Images smaller than this on either side are not searched."""

MIN_CONTRAST = 2.0
"""Images whose grayscale standard deviation is below this are treated as blank."""

MIN_CONTOUR_FRACTION = 0.01
"""Contours smaller than this fraction of the image are never considered."""


class QuadDetector(Protocol):
    name: str

    def detect(self, image: Image) -> Quad | None: ...


class DocumentLocator(Protocol):
    def detect_quad(self, image: Image) -> Detection: ...


# --------------------------------------------------------------------------- helpers


def _searchable_gray(image: Image) -> Image | None:
    """Grayscale version of ``image``, or None if it is too small or blank to search."""
    if image.ndim not in (2, 3) or min(image.shape[:2]) < MIN_SIDE:
        return None
    gray = to_gray(image)
    if float(gray.std()) < MIN_CONTRAST:
        return None
    return gray


def _quad(points: ArrayLike) -> Quad:
    return Quad(order_corners(np.asarray(points).reshape(4, 2)))


def _touches_border(contour: MatLike, shape: tuple[int, ...]) -> bool:
    x, y, w, h = cv2.boundingRect(contour)
    return x <= 1 or y <= 1 or x + w >= shape[1] - 1 or y + h >= shape[0] - 1


def _largest_quad_contour(mask: Image) -> Quad | None:
    """Largest outer boundary of a white region that simplifies to a convex 4-gon.

    Only outer boundaries are considered (hole boundaries are offset copies of
    neighboring shapes), and regions touching the frame edge are skipped: they
    are background, not a document.
    """
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:  # hierarchy is None in that case
        return None
    outer = [c for c, h in zip(contours, hierarchy[0], strict=True) if h[3] < 0]
    min_area = MIN_CONTOUR_FRACTION * mask.shape[0] * mask.shape[1]
    for contour in sorted(outer, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(contour) < min_area:
            break
        if _touches_border(contour, mask.shape):
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return _quad(approx)
    return None


def _kernel(size: int) -> NDArray[np.uint8]:
    return np.ones((size, size), dtype=np.uint8)


# --------------------------------------------------------------------------- detectors


class CannyContourDetector:
    """Grayscale, Gaussian blur, Canny edges, largest contour approximated to 4 points."""

    name = "canny"

    def __init__(self, low: int = 75, high: int = 200) -> None:
        self._low = low
        self._high = high

    def detect(self, image: Image) -> Quad | None:
        gray = _searchable_gray(image)
        if gray is None:
            return None
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self._low, self._high)
        edges = cv2.dilate(edges, _kernel(3), iterations=1)
        return _largest_quad_contour(np.asarray(edges, dtype=np.uint8))


class AdaptiveThresholdDetector:
    """Adaptive threshold + morphological close, then the same contour-to-quad step.

    Picks up faint boundaries (white paper on a light table) that Canny's global
    thresholds miss, because the threshold follows the local mean: just outside a
    brighter page the table is darker than its neighborhood, which draws a dark
    ring around the page however small the contrast is. The page is then the
    white region enclosed by that ring.
    """

    name = "adaptive"

    def __init__(self, block_fraction: float = 0.03, offset: float = 2.0) -> None:
        self._block_fraction = block_fraction
        self._offset = offset

    def detect(self, image: Image) -> Quad | None:
        gray = _searchable_gray(image)
        if gray is None:
            return None
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        block = odd(self._block_fraction * max(gray.shape), minimum=11)
        mask = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            block,
            self._offset,
        )
        # Close (on the dark ring): thicken it so faint corners stay sealed off.
        mask = cv2.erode(mask, _kernel(3), iterations=1)
        return _largest_quad_contour(np.asarray(mask, dtype=np.uint8))


class ConvexHullDetector:
    """Otsu foreground, convex hull of the largest blob, reduced to 4 points by minAreaRect.

    Rescues outlines that do not simplify to exactly 4 vertices: a folded or
    occluded corner, a thumb over an edge, a slightly crumpled receipt.
    """

    name = "hull"

    def detect(self, image: Image) -> Quad | None:
        gray = _searchable_gray(image)
        if gray is None:
            return None
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = np.asarray(mask, dtype=np.uint8)
        if _border_is_mostly_foreground(mask):
            mask = cv2.bitwise_not(mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(7))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < MIN_CONTOUR_FRACTION * mask.size:
            return None
        hull = cv2.convexHull(largest)
        box = cv2.boxPoints(cv2.minAreaRect(hull))
        return _quad(np.asarray(box, dtype=np.float32))


def _border_is_mostly_foreground(mask: Image) -> bool:
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    return float(border.mean()) > 127.0


class WholeImageFallback:
    """Always answers with the full-image rectangle. Last resort only."""

    name = WHOLE_IMAGE_STAGE

    def detect(self, image: Image) -> Quad | None:
        if image.ndim not in (2, 3) or image.size == 0:
            return None
        return whole_image_quad(image.shape)


# --------------------------------------------------------------------------- chain


class DetectorChain:
    """Ask each detector in order; accept the first plausible proposal.

    If none is plausible, the ``fallback`` answers and the result is flagged
    ``is_fallback=True``. The chain therefore always returns a Detection.
    """

    def __init__(
        self,
        detectors: Sequence[QuadDetector],
        fallback: QuadDetector | None = None,
        min_area_ratio: float = 0.05,
    ) -> None:
        self._detectors = tuple(detectors)
        self._fallback: QuadDetector = fallback if fallback is not None else WholeImageFallback()
        self._min_area_ratio = min_area_ratio

    @property
    def stages(self) -> tuple[str, ...]:
        return (*(d.name for d in self._detectors), self._fallback.name)

    def detect_quad(self, image: Image) -> Detection:
        shape = image.shape[:2]
        for detector in self._detectors:
            candidate = detector.detect(image)
            if candidate is not None and is_plausible(candidate, shape, self._min_area_ratio):
                return Detection(candidate, detector.name, is_fallback=False)
        quad = self._fallback.detect(image)
        if quad is None:
            quad = whole_image_quad(shape)
        return Detection(quad, self._fallback.name, is_fallback=True)
