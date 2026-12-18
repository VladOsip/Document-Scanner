from __future__ import annotations

import numpy as np
import pytest

from docscan.detection import DetectorChain, WholeImageFallback
from docscan.factory import build_chain
from docscan.types import WHOLE_IMAGE_STAGE, Quad
from factories import low_contrast_document, make_document, occlude_corner, rotated_rectangle

IMAGE = np.zeros((480, 640, 3), np.uint8)
GOOD = Quad(np.array([[100, 50], [540, 60], [530, 430], [90, 420]], np.float32))
TINY = Quad(np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32))
CONCAVE = Quad(np.array([[100, 100], [500, 100], [300, 150], [300, 400]], np.float32))


class FakeDetector:
    def __init__(self, name: str, answer: Quad | None) -> None:
        self.name = name
        self._answer = answer
        self.calls = 0

    def detect(self, image: np.ndarray) -> Quad | None:
        self.calls += 1
        return self._answer


def test_first_plausible_candidate_wins() -> None:
    first, second = FakeDetector("first", GOOD), FakeDetector("second", GOOD)
    detection = DetectorChain([first, second]).detect_quad(IMAGE)
    assert detection.stage == "first"
    assert detection.is_fallback is False
    assert second.calls == 0


def test_implausible_candidates_are_skipped() -> None:
    chain = DetectorChain([
        FakeDetector("tiny", TINY),
        FakeDetector("concave", CONCAVE),
        FakeDetector("none", None),
        FakeDetector("good", GOOD),
    ])
    detection = chain.detect_quad(IMAGE)
    assert detection.stage == "good"
    np.testing.assert_array_equal(detection.quad.points, GOOD.points)


def test_min_area_ratio_is_configurable() -> None:
    chain = DetectorChain([FakeDetector("tiny", TINY)], min_area_ratio=0.0001)
    assert chain.detect_quad(IMAGE).stage == "tiny"


def test_whole_image_fallback_answers_when_nothing_is_plausible() -> None:
    chain = DetectorChain([FakeDetector("none", None), FakeDetector("tiny", TINY)],
                          fallback=WholeImageFallback())
    detection = chain.detect_quad(IMAGE)
    assert detection.stage == WHOLE_IMAGE_STAGE
    assert detection.is_fallback is True
    np.testing.assert_array_equal(detection.quad.points, [[0, 0], [639, 0], [639, 479], [0, 479]])


def test_fallback_defaults_to_whole_image() -> None:
    assert DetectorChain([]).detect_quad(IMAGE).stage == WHOLE_IMAGE_STAGE


def test_fallback_that_returns_none_still_yields_the_whole_image() -> None:
    detection = DetectorChain([], fallback=FakeDetector("broken", None)).detect_quad(IMAGE)
    assert detection.is_fallback is True
    assert detection.stage == "broken"
    np.testing.assert_array_equal(detection.quad.points[2], [639, 479])


def test_stages_lists_detectors_then_fallback() -> None:
    chain = DetectorChain([FakeDetector("a", None), FakeDetector("b", None)])
    assert chain.stages == ("a", "b", WHOLE_IMAGE_STAGE)


# --------------------------------------------------------------------------- real chain


@pytest.mark.parametrize(("make_image", "expected_stage"), [
    (lambda: make_document().image, "canny"),
    (lambda: low_contrast_document().image, "adaptive"),
    (lambda: occlude_corner(make_document(corners=rotated_rectangle((320, 240), 300, 380, 12)),
                            0, 0.3), "hull"),
    (lambda: np.full((480, 640, 3), 128, np.uint8), WHOLE_IMAGE_STAGE),
], ids=["easy", "low_contrast", "occluded_corner", "blank"])
def test_real_chain_records_which_stage_rescued_the_photo(
    make_image: object, expected_stage: str
) -> None:
    detection = build_chain().detect_quad(make_image())  # type: ignore[operator]
    assert detection.stage == expected_stage
    assert detection.is_fallback == (expected_stage == WHOLE_IMAGE_STAGE)


def test_build_chain_rejects_unknown_stage() -> None:
    with pytest.raises(ValueError, match="sobel"):
        build_chain(["canny", "sobel"])
