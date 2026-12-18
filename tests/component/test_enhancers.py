from __future__ import annotations

import numpy as np
import pytest

from docscan.enhance import (
    BinaryEnhancer,
    ColorEnhancer,
    Enhancer,
    GrayEnhancer,
    OtsuEnhancer,
    flatten_illumination,
)
from docscan.imaging import to_gray
from factories import add_shadow_gradient, make_texture

ALL_ENHANCERS = [ColorEnhancer(), GrayEnhancer(), BinaryEnhancer(), OtsuEnhancer()]


@pytest.fixture
def page() -> np.ndarray:
    return make_texture()


@pytest.fixture
def ink_mask(page: np.ndarray) -> np.ndarray:
    return to_gray(page) < 128


def test_color_returns_the_image_unchanged_but_not_the_same_object(page: np.ndarray) -> None:
    out = ColorEnhancer().apply(page)
    np.testing.assert_array_equal(out, page)
    assert out is not page


def test_gray_returns_single_channel(page: np.ndarray) -> None:
    out = GrayEnhancer().apply(page)
    assert out.shape == page.shape[:2]
    assert out.dtype == np.uint8


@pytest.mark.parametrize("enhancer", ALL_ENHANCERS, ids=lambda e: type(e).__name__)
def test_enhancers_keep_size_and_do_not_mutate_input(enhancer: Enhancer, page: np.ndarray) -> None:
    before = page.copy()
    out = enhancer.apply(page)
    assert out.shape[:2] == page.shape[:2]
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(page, before)


@pytest.mark.parametrize("enhancer", ALL_ENHANCERS, ids=lambda e: type(e).__name__)
def test_enhancers_accept_grayscale_input(enhancer: Enhancer, page: np.ndarray) -> None:
    assert enhancer.apply(to_gray(page)).shape == page.shape[:2]


def test_binary_output_is_strictly_black_and_white(page: np.ndarray) -> None:
    assert set(np.unique(BinaryEnhancer().apply(page))) <= {0, 255}


def test_binary_keeps_ink_black_and_paper_white(page: np.ndarray, ink_mask: np.ndarray) -> None:
    out = BinaryEnhancer().apply(page)
    assert (out[ink_mask] == 0).mean() > 0.9
    assert (out[~ink_mask] == 255).mean() > 0.95


def test_binary_survives_a_strong_shadow_where_global_otsu_struggles(
    page: np.ndarray, ink_mask: np.ndarray
) -> None:
    shadowed = add_shadow_gradient(page, strength=0.8)
    adaptive = BinaryEnhancer().apply(shadowed)
    otsu = OtsuEnhancer().apply(shadowed)
    adaptive_paper_ok = (adaptive[~ink_mask] == 255).mean()
    otsu_paper_ok = (otsu[~ink_mask] == 255).mean()
    assert adaptive_paper_ok > 0.95
    assert adaptive_paper_ok > otsu_paper_ok


def test_flatten_illumination_evens_out_a_shadow(page: np.ndarray, ink_mask: np.ndarray) -> None:
    shadowed = to_gray(add_shadow_gradient(page, strength=0.6))
    flat = flatten_illumination(shadowed)
    paper_before = shadowed[~ink_mask].astype(float)
    paper_after = flat[~ink_mask].astype(float)
    assert paper_after.std() < paper_before.std() / 2
