from __future__ import annotations

import numpy as np
import pytest

from docscan.imaging import to_gray
from docscan.quality import area_ratio, assess, blur_score, glare_ratio
from docscan.types import FAIL, PASS, WARN, WHOLE_IMAGE_STAGE, Quad, Thresholds
from factories import add_blur, add_glare, make_texture

SHAPE = (480, 640)
BIG_QUAD = Quad(np.array([[100, 50], [540, 50], [540, 430], [100, 430]], np.float32))  # 0.54
SMALL_QUAD = Quad(np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32))  # 0.03


@pytest.fixture
def sharp_page() -> np.ndarray:
    return make_texture()


# --------------------------------------------------------------------------- metrics


def test_blur_score_is_lower_for_a_blurred_copy(sharp_page: np.ndarray) -> None:
    sharp = blur_score(to_gray(sharp_page))
    blurred = blur_score(to_gray(add_blur(sharp_page, 2.0)))
    assert blurred < sharp


def test_blur_score_decreases_monotonically_with_sigma(sharp_page: np.ndarray) -> None:
    scores = [blur_score(to_gray(add_blur(sharp_page, s))) for s in (0.5, 1, 2, 4)]
    assert scores == sorted(scores, reverse=True)


def test_blur_score_of_a_flat_image_is_zero() -> None:
    assert blur_score(np.full((50, 50), 128, np.uint8)) == 0.0


def test_glare_ratio_with_exactly_ten_percent_clipped() -> None:
    gray = np.full((100, 100), 128, np.uint8)
    assert glare_ratio(add_glare(gray, 0.10)) == pytest.approx(0.10)


def test_glare_ratio_respects_level() -> None:
    gray = np.full((10, 10), 245, np.uint8)
    assert glare_ratio(gray, level=250) == 0.0
    assert glare_ratio(gray, level=240) == 1.0


def test_glare_ratio_of_empty_image_is_zero() -> None:
    assert glare_ratio(np.zeros((0, 0), np.uint8)) == 0.0


def test_area_ratio() -> None:
    assert area_ratio(BIG_QUAD, SHAPE) == pytest.approx(440 * 380 / (480 * 640))


# --------------------------------------------------------------------------- assess


def test_assess_passes_a_sharp_clean_large_document(sharp_page: np.ndarray) -> None:
    report = assess(sharp_page, BIG_QUAD, SHAPE, "canny", Thresholds())
    assert report.verdicts == {"blur": PASS, "glare": PASS, "area": PASS}
    assert report.overall == PASS
    assert report.detection_stage == "canny"


def test_assess_fails_blur_on_a_featureless_page() -> None:
    flat = np.full((400, 300, 3), 200, np.uint8)
    report = assess(flat, BIG_QUAD, SHAPE, "canny", Thresholds())
    assert report.verdicts["blur"] == FAIL
    assert report.overall == FAIL


def test_assess_uses_injected_thresholds(sharp_page: np.ndarray) -> None:
    score = blur_score(to_gray(sharp_page))
    warn_only = Thresholds(blur_warn=score + 1, blur_fail=score - 1)
    assert assess(sharp_page, BIG_QUAD, SHAPE, "canny", warn_only).verdicts["blur"] == WARN


@pytest.mark.parametrize(("fraction", "verdict"), [(0.0, PASS), (0.05, WARN), (0.10, FAIL)])
def test_assess_glare_verdicts(sharp_page: np.ndarray, fraction: float, verdict: str) -> None:
    report = assess(add_glare(sharp_page, fraction), BIG_QUAD, SHAPE, "canny", Thresholds())
    assert report.verdicts["glare"] == verdict


def test_assess_fails_area_when_document_fills_little_of_the_frame(
    sharp_page: np.ndarray,
) -> None:
    report = assess(sharp_page, SMALL_QUAD, SHAPE, "canny", Thresholds())
    assert report.verdicts["area"] == FAIL
    assert report.overall == FAIL


def test_assess_caps_whole_image_fallback_at_warn(sharp_page: np.ndarray) -> None:
    report = assess(sharp_page, BIG_QUAD, SHAPE, WHOLE_IMAGE_STAGE, Thresholds())
    assert all(v == PASS for v in report.verdicts.values())
    assert report.overall == WARN


def test_assess_explicit_fallback_flag_overrides_stage_name(sharp_page: np.ndarray) -> None:
    report = assess(sharp_page, BIG_QUAD, SHAPE, "manual", Thresholds(), is_fallback=True)
    assert report.overall == WARN


def test_assess_fallback_does_not_hide_a_fail() -> None:
    flat = np.full((400, 300), 200, np.uint8)
    report = assess(flat, BIG_QUAD, SHAPE, WHOLE_IMAGE_STAGE, Thresholds())
    assert report.overall == FAIL


def test_assess_measures_blur_on_the_warped_document_not_the_photo(
    sharp_page: np.ndarray,
) -> None:
    blurry_document = add_blur(sharp_page, 6)
    report = assess(blurry_document, BIG_QUAD, SHAPE, "canny", Thresholds())
    assert report.verdicts["blur"] == FAIL
