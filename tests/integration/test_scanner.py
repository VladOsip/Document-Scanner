from __future__ import annotations

import cv2
import numpy as np
import pytest

from docscan.errors import InvalidImageError, UnknownModeError
from docscan.factory import MODES, default_scanner
from docscan.scanner import Scanner
from docscan.types import FAIL, PASS, WARN, WHOLE_IMAGE_STAGE, Detection, Quad, Thresholds
from factories import (
    SyntheticDocument,
    add_blur,
    blank,
    low_contrast_document,
    make_document,
    max_corner_distance,
)


class RecordingLocator:
    def __init__(self, log: list[str], detection: Detection) -> None:
        self._log = log
        self._detection = detection
        self.seen_shapes: list[tuple[int, ...]] = []

    def detect_quad(self, image: np.ndarray) -> Detection:
        self._log.append("detect")
        self.seen_shapes.append(image.shape)
        return self._detection


class RecordingEnhancer:
    def __init__(self, log: list[str]) -> None:
        self._log = log
        self.seen_shapes: list[tuple[int, ...]] = []

    def apply(self, warped: np.ndarray) -> np.ndarray:
        self._log.append("enhance")
        self.seen_shapes.append(warped.shape)
        return np.full(warped.shape[:2], 7, np.uint8)


SMALL_QUAD = Quad(np.array([[50, 25], [450, 25], [450, 225], [50, 225]], np.float32))


def make_scanner(log: list[str], max_side: int = 1000, stage: str = "fake"):  # type: ignore[no-untyped-def]
    locator = RecordingLocator(log, Detection(SMALL_QUAD, stage))
    enhancer = RecordingEnhancer(log)
    scanner = Scanner(locator, {"fake": enhancer}, Thresholds(), max_side=max_side)
    return scanner, locator, enhancer


# --------------------------------------------------------------------------- with fakes


def test_steps_run_in_the_documented_order() -> None:
    log: list[str] = []
    scanner, _, _ = make_scanner(log)
    scanner.scan(np.zeros((300, 500, 3), np.uint8), mode="fake")
    assert log == ["detect", "enhance"]


def test_unknown_mode_raises_before_any_work() -> None:
    log: list[str] = []
    scanner, _, _ = make_scanner(log)
    with pytest.raises(UnknownModeError, match="nope"):
        scanner.scan(np.zeros((300, 500, 3), np.uint8), mode="nope")
    assert log == []


def test_invalid_image_raises() -> None:
    scanner, _, _ = make_scanner([])
    with pytest.raises(InvalidImageError):
        scanner.scan(np.zeros((0, 0, 3), np.uint8), mode="fake")


def test_result_carries_the_detectors_stage_name_and_the_enhanced_image() -> None:
    scanner, _, _ = make_scanner([], stage="adaptive")
    result = scanner.scan(np.zeros((300, 500, 3), np.uint8), mode="fake")
    assert result.detection.stage == "adaptive"
    assert result.report.detection_stage == "adaptive"
    assert np.all(result.image == 7)


def test_detection_runs_on_the_downscaled_image_and_is_scaled_back() -> None:
    scanner, locator, enhancer = make_scanner([], max_side=500)
    result = scanner.scan(np.zeros((500, 1000, 3), np.uint8), mode="fake")
    assert locator.seen_shapes == [(250, 500, 3)]
    np.testing.assert_allclose(result.detection.quad.points, SMALL_QUAD.points * 2)
    assert enhancer.seen_shapes == [(401, 801, 3)]  # warped at full resolution


def test_fallback_detection_caps_the_report_at_warn() -> None:
    log: list[str] = []
    locator = RecordingLocator(log, Detection(SMALL_QUAD, "custom_fallback", is_fallback=True))
    page = cv2.resize(make_document().texture, (400, 200))
    image = np.zeros((300, 500, 3), np.uint8)
    image[25:225, 50:450] = page
    scanner = Scanner(locator, {"fake": RecordingEnhancer(log)}, Thresholds(min_area_ratio=0.1))
    assert scanner.scan(image, mode="fake").report.overall == WARN


def test_scanner_rejects_non_positive_max_side() -> None:
    with pytest.raises(ValueError):
        Scanner(RecordingLocator([], Detection(SMALL_QUAD, "x")), {}, Thresholds(), max_side=0)


# --------------------------------------------------------------------------- real chain


def test_default_scanner_exposes_the_three_modes() -> None:
    assert default_scanner().modes == MODES == ("color", "gray", "bw")


def test_real_chain_scans_an_easy_document(easy_document: SyntheticDocument) -> None:
    result = default_scanner().scan(easy_document.image)
    assert result.detection.stage == "canny"
    assert max_corner_distance(result.detection.quad, easy_document.quad) < 4
    assert result.report.overall == PASS
    assert result.image.ndim == 3


@pytest.mark.parametrize(("mode", "ndim"), [("color", 3), ("gray", 2), ("bw", 2)])
def test_real_chain_honors_mode(easy_document: SyntheticDocument, mode: str, ndim: int) -> None:
    assert default_scanner().scan(easy_document.image, mode=mode).image.ndim == ndim


def test_real_chain_on_a_high_resolution_photo_maps_corners_back() -> None:
    scale = 4
    corners = [(130 * scale, 70 * scale), (500 * scale, 95 * scale),
               (530 * scale, 420 * scale), (105 * scale, 395 * scale)]
    document = make_document(size=(640 * scale, 480 * scale), corners=corners)
    result = default_scanner(max_side=640).scan(document.image)
    assert result.detection.stage == "canny"
    assert max_corner_distance(result.detection.quad, document.quad) < 4 * scale


def test_real_chain_rescues_low_contrast_with_adaptive() -> None:
    document = low_contrast_document()
    result = default_scanner().scan(document.image)
    assert result.detection.stage == "adaptive"
    assert max_corner_distance(result.detection.quad, document.quad) < 4


def test_blank_photo_falls_back_and_says_so() -> None:
    result = default_scanner().scan(blank())
    assert result.detection.stage == WHOLE_IMAGE_STAGE
    assert result.detection.is_fallback
    assert result.report.overall in (WARN, FAIL)


def test_blurry_photo_is_still_scanned_but_reported_as_fail(
    easy_document: SyntheticDocument,
) -> None:
    result = default_scanner().scan(add_blur(easy_document.image, 6))
    assert result.image.size > 0
    assert result.report.verdicts["blur"] == FAIL
    assert result.report.overall == FAIL


def test_small_document_in_a_big_frame_fails_area() -> None:
    # ~8% of the frame: above the detection floor (5%), below the quality floor (15%).
    corners = [(240, 160), (400, 165), (398, 320), (238, 316)]
    document = make_document(corners=corners)
    result = default_scanner().scan(document.image)
    assert not result.detection.is_fallback
    assert result.report.verdicts["area"] == FAIL
