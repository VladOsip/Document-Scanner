"""Each detector on synthetic images with known ground truth.

Each fallback stage is here because a failing test demanded it: the low-contrast
page defeats Canny (-> adaptive), the occluded corner defeats both contour
detectors (-> hull).
"""

from __future__ import annotations

import numpy as np
import pytest

from docscan.detection import (
    AdaptiveThresholdDetector,
    CannyContourDetector,
    ConvexHullDetector,
    QuadDetector,
    WholeImageFallback,
)
from docscan.evaluation.metrics import polygon_iou
from factories import (
    SyntheticDocument,
    add_blur,
    add_noise,
    add_shadow_gradient,
    blank,
    low_contrast_document,
    make_document,
    max_corner_distance,
    occlude_corner,
    rotated_rectangle,
)

TOLERANCE_PX = 4.0

CONTOUR_DETECTORS = [CannyContourDetector(), AdaptiveThresholdDetector()]


def _near(found: object, document: SyntheticDocument, tolerance: float = TOLERANCE_PX) -> bool:
    from docscan.types import Quad

    assert isinstance(found, Quad), f"expected a Quad, got {found!r}"
    return max_corner_distance(found, document.quad) <= tolerance


# --------------------------------------------------------------------------- easy cases


@pytest.mark.parametrize("detector", CONTOUR_DETECTORS, ids=lambda d: d.name)
def test_contour_detectors_find_the_easy_document(
    detector: QuadDetector, easy_document: SyntheticDocument
) -> None:
    assert _near(detector.detect(easy_document.image), easy_document)


@pytest.mark.parametrize("detector", CONTOUR_DETECTORS, ids=lambda d: d.name)
@pytest.mark.parametrize("degrees", [-25, 10, 25])
def test_contour_detectors_find_a_rotated_document(detector: QuadDetector, degrees: int) -> None:
    document = make_document(corners=rotated_rectangle((320, 240), 300, 380, degrees))
    assert _near(detector.detect(document.image), document)


@pytest.mark.parametrize("detector", CONTOUR_DETECTORS, ids=lambda d: d.name)
@pytest.mark.parametrize("degrade", [
    lambda img: add_blur(img, 2.0),
    lambda img: add_noise(img, 10.0),
    lambda img: add_shadow_gradient(img, 0.6),
], ids=["blur", "noise", "shadow"])
def test_contour_detectors_survive_mild_degradation(
    detector: QuadDetector, degrade: object, easy_document: SyntheticDocument
) -> None:
    image = degrade(easy_document.image)  # type: ignore[operator]
    assert _near(detector.detect(image), easy_document)


def test_hull_finds_a_rotated_rectangular_document() -> None:
    document = make_document(corners=rotated_rectangle((320, 240), 300, 380, 15))
    assert _near(ConvexHullDetector().detect(document.image), document)


def test_hull_approximates_a_perspective_trapezoid_with_a_rectangle(
    easy_document: SyntheticDocument,
) -> None:
    # minAreaRect can only return rectangles: close, but not corner-exact.
    found = ConvexHullDetector().detect(easy_document.image)
    assert found is not None
    assert polygon_iou(found, easy_document.quad) > 0.9


def test_hull_handles_a_page_darker_than_its_background() -> None:
    from factories import make_texture

    dark_page = make_texture(paper=60, ink=10)
    document = make_document(corners=rotated_rectangle((320, 240), 300, 380, 15),
                             texture=dark_page, background=220)
    assert _near(ConvexHullDetector().detect(document.image), document)


# --------------------------------------------------------------------------- hard cases


def test_low_contrast_page_defeats_canny() -> None:
    document = low_contrast_document()
    found = CannyContourDetector().detect(document.image)
    assert found is None or polygon_iou(found, document.quad) < 0.9


def test_adaptive_threshold_rescues_the_low_contrast_page() -> None:
    document = low_contrast_document()
    assert _near(AdaptiveThresholdDetector().detect(document.image), document)


def test_occluded_corner_defeats_both_contour_detectors() -> None:
    document = make_document(corners=rotated_rectangle((320, 240), 300, 380, 12))
    image = occlude_corner(document, corner=0, fraction=0.3)
    for detector in CONTOUR_DETECTORS:
        found = detector.detect(image)
        assert found is None or max_corner_distance(found, document.quad) > TOLERANCE_PX


def test_convex_hull_rescues_the_occluded_corner() -> None:
    document = make_document(corners=rotated_rectangle((320, 240), 300, 380, 12))
    image = occlude_corner(document, corner=0, fraction=0.3)
    assert _near(ConvexHullDetector().detect(image), document)


# --------------------------------------------------------------------------- not found


@pytest.mark.parametrize("detector", [*CONTOUR_DETECTORS, ConvexHullDetector()],
                         ids=lambda d: d.name)
def test_detectors_return_none_on_a_blank_image(detector: QuadDetector) -> None:
    assert detector.detect(blank()) is None


def test_whole_image_fallback_always_returns_the_frame() -> None:
    found = WholeImageFallback().detect(blank((200, 100)))
    assert found is not None
    np.testing.assert_array_equal(found.points, [[0, 0], [199, 0], [199, 99], [0, 99]])
