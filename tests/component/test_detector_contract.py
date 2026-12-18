"""The QuadDetector contract, run against every implementation (Liskov, enforced).

A new detector must pass this suite before it is allowed into the chain:
return a Quad or None, never raise on awkward input, and always (4, 2) float32.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from docscan.detection import (
    AdaptiveThresholdDetector,
    CannyContourDetector,
    ConvexHullDetector,
    QuadDetector,
    WholeImageFallback,
)
from docscan.types import Quad
from factories import blank, make_document, noise_image

ALL_DETECTORS: list[Callable[[], QuadDetector]] = [
    CannyContourDetector,
    AdaptiveThresholdDetector,
    ConvexHullDetector,
    WholeImageFallback,
]

AWKWARD_IMAGES: dict[str, Callable[[], np.ndarray]] = {
    "blank": lambda: blank(),
    "black": lambda: blank(value=0),
    "white": lambda: blank(value=255),
    "noise": lambda: noise_image(),
    "tiny_1x1": lambda: np.zeros((1, 1, 3), np.uint8),
    "tiny_3x3": lambda: np.full((3, 3, 3), 200, np.uint8),
    "thin_strip": lambda: noise_image((500, 2)),
    "grayscale_2d": lambda: make_document().image[:, :, 0].copy(),
    "single_channel_3d": lambda: make_document().image[:, :, :1].copy(),
    "bgra": lambda: np.dstack([make_document().image, np.full((480, 640), 255, np.uint8)]),
    "easy_document": lambda: make_document().image,
}


@pytest.fixture(params=ALL_DETECTORS, ids=lambda f: f.__name__)
def detector(request: pytest.FixtureRequest) -> QuadDetector:
    factory: Callable[[], QuadDetector] = request.param
    return factory()


def test_detector_has_a_non_empty_name(detector: QuadDetector) -> None:
    assert isinstance(detector.name, str) and detector.name


@pytest.mark.parametrize("image_name", list(AWKWARD_IMAGES))
def test_detector_returns_quad_or_none_and_never_raises(
    detector: QuadDetector, image_name: str
) -> None:
    result = detector.detect(AWKWARD_IMAGES[image_name]())
    assert result is None or isinstance(result, Quad)
    if result is not None:
        assert result.points.shape == (4, 2)
        assert result.points.dtype == np.float32
        assert np.all(np.isfinite(result.points))


def test_detector_does_not_modify_its_input(detector: QuadDetector) -> None:
    image = make_document().image
    before = image.copy()
    detector.detect(image)
    np.testing.assert_array_equal(image, before)


def test_detector_is_deterministic(detector: QuadDetector) -> None:
    image = make_document().image
    first, second = detector.detect(image), detector.detect(image)
    assert (first is None) == (second is None)
    if first is not None and second is not None:
        np.testing.assert_array_equal(first.points, second.points)
