from __future__ import annotations

import numpy as np
import pytest

from docscan.errors import InvalidImageError
from docscan.scanner import downscale, require_image


def test_downscale_leaves_small_images_alone() -> None:
    image = np.zeros((400, 600, 3), np.uint8)
    small, factor = downscale(image, 1000)
    assert small is image
    assert factor == 1.0


def test_downscale_caps_the_longest_side() -> None:
    image = np.zeros((1500, 3000, 3), np.uint8)
    small, factor = downscale(image, 1000)
    assert small.shape == (500, 1000, 3)
    assert factor == pytest.approx(1 / 3)


def test_downscale_works_on_portrait_images() -> None:
    small, factor = downscale(np.zeros((2000, 1000), np.uint8), 500)
    assert small.shape == (500, 250)
    assert factor == 0.25


@pytest.mark.parametrize("bad", [
    None,
    "photo.jpg",
    np.zeros((0, 0, 3), np.uint8),
    np.zeros((10, 10), np.float32),
    np.zeros((10,), np.uint8),
    np.zeros((10, 10, 2), np.uint8),
])
def test_require_image_rejects_invalid_input(bad: object) -> None:
    with pytest.raises(InvalidImageError):
        require_image(bad)


@pytest.mark.parametrize("shape", [(10, 10), (10, 10, 1), (10, 10, 3), (10, 10, 4)])
def test_require_image_accepts_gray_bgr_bgra(shape: tuple[int, ...]) -> None:
    image = np.zeros(shape, np.uint8)
    assert require_image(image) is image
