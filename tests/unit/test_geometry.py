from __future__ import annotations

import itertools

import numpy as np
import pytest

from docscan.geometry import (
    is_convex,
    is_plausible,
    order_corners,
    output_size,
    polygon_area,
    whole_image_quad,
)
from docscan.types import Quad
from factories import rotated_rectangle

TL, TR, BR, BL = (100, 50), (400, 70), (420, 380), (90, 360)
ORDERED = np.array([TL, TR, BR, BL], dtype=np.float32)


def quad(*points: tuple[float, float]) -> Quad:
    return Quad(np.array(points, dtype=np.float32))


# --------------------------------------------------------------------------- order_corners


@pytest.mark.parametrize("permutation", list(itertools.permutations(range(4))))
def test_order_corners_is_independent_of_input_order(permutation: tuple[int, ...]) -> None:
    shuffled = ORDERED[list(permutation)]
    np.testing.assert_array_equal(order_corners(shuffled), ORDERED)


@pytest.mark.parametrize("degrees", [-30, -15, 15, 30])
def test_order_corners_handles_rotated_documents(degrees: float) -> None:
    # A tall rectangle rotated 30 degrees: the sum/difference trick picks the wrong TL here.
    corners = np.array(rotated_rectangle((320, 240), 200, 300, degrees), dtype=np.float32)
    for permutation in itertools.permutations(range(4)):
        np.testing.assert_allclose(order_corners(corners[list(permutation)]), corners)


@pytest.mark.parametrize("corners", [
    [(122, 157), (450, 168), (291, 588), (80, 242)],
    [(182, 272), (330, 17), (452, 323), (198, 473)],
])
def test_order_corners_survives_quads_where_sum_difference_picks_a_corner_twice(
    corners: list[tuple[int, int]],
) -> None:
    c = np.array(corners, dtype=np.float32)
    s, d = c.sum(axis=1), np.diff(c, axis=1).ravel()
    naive = [s.argmin(), d.argmin(), s.argmax(), d.argmax()]
    assert len(set(naive)) < 4, "fixture should make the naive trick return a duplicate"
    for permutation in itertools.permutations(range(4)):
        np.testing.assert_allclose(order_corners(c[list(permutation)]), c)


def test_order_corners_returns_float32_4x2() -> None:
    result = order_corners([[0, 0], [1, 0], [1, 1], [0, 1]])
    assert result.shape == (4, 2)
    assert result.dtype == np.float32


def test_order_corners_requires_exactly_four_points() -> None:
    with pytest.raises(ValueError):
        order_corners([[0, 0], [1, 0], [1, 1]])


# --------------------------------------------------------------------------- output_size


def test_output_size_preserves_a_3_to_4_aspect_ratio() -> None:
    assert output_size(quad((0, 0), (299, 0), (299, 399), (0, 399))) == (300, 400)


def test_output_size_counts_pixel_centers_inclusively() -> None:
    assert output_size(quad((10, 20), (60, 20), (60, 70), (10, 70))) == (51, 51)


def test_output_size_uses_the_longer_of_opposite_edges() -> None:
    # Top edge 200, bottom edge 300; left edge 100, right edge ~141.
    trapezoid = quad((0, 0), (200, 0), (300, 100), (0, 100))
    width, height = output_size(trapezoid)
    assert width == 301
    assert height == round(np.hypot(100, 100)) + 1


def test_output_size_is_at_least_one_pixel() -> None:
    assert output_size(quad((5, 5), (5, 5), (5, 5), (5, 5))) == (1, 1)


# --------------------------------------------------------------------------- polygon_area


def test_polygon_area_of_rectangle() -> None:
    assert polygon_area(quad((0, 0), (30, 0), (30, 40), (0, 40))) == pytest.approx(1200)


def test_polygon_area_is_unsigned() -> None:
    clockwise = quad((0, 0), (10, 0), (10, 10), (0, 10))
    counter = quad((0, 0), (0, 10), (10, 10), (10, 0))
    assert polygon_area(clockwise) == polygon_area(counter) == pytest.approx(100)


def test_polygon_area_of_trapezoid() -> None:
    assert polygon_area(quad((0, 0), (4, 0), (3, 2), (1, 2))) == pytest.approx(6)


# --------------------------------------------------------------------------- is_plausible

IMAGE = (480, 640)


def test_is_plausible_accepts_a_large_convex_quad() -> None:
    assert is_plausible(Quad(ORDERED), IMAGE, min_area_ratio=0.15)


def test_is_plausible_rejects_a_concave_quad() -> None:
    dart = quad((100, 100), (500, 100), (300, 150), (300, 400))
    assert not is_convex(dart)
    assert not is_plausible(dart, IMAGE, min_area_ratio=0.0)


def test_is_plausible_rejects_a_tiny_quad() -> None:
    tiny = quad((10, 10), (40, 10), (40, 40), (10, 40))
    assert not is_plausible(tiny, IMAGE, min_area_ratio=0.15)
    assert is_plausible(tiny, IMAGE, min_area_ratio=0.001)


def test_is_plausible_rejects_a_degenerate_collinear_quad() -> None:
    line = quad((0, 0), (100, 100), (200, 200), (300, 300))
    assert not is_plausible(line, IMAGE, min_area_ratio=0.0)


def test_is_plausible_rejects_three_collinear_corners() -> None:
    triangle_ish = quad((0, 0), (300, 0), (600, 0), (300, 400))
    assert not is_plausible(triangle_ish, IMAGE, min_area_ratio=0.0)


def test_is_plausible_rejects_a_self_intersecting_bowtie() -> None:
    bowtie = quad((0, 0), (400, 400), (400, 0), (0, 400))
    assert not is_plausible(bowtie, IMAGE, min_area_ratio=0.0)


def test_is_plausible_rejects_non_finite_points() -> None:
    assert not is_plausible(quad((0, 0), (np.nan, 0), (10, 10), (0, 10)), IMAGE, 0.0)


def test_whole_image_quad_covers_the_frame() -> None:
    full = whole_image_quad((480, 640, 3))
    np.testing.assert_array_equal(full.points, [[0, 0], [639, 0], [639, 479], [0, 479]])
    assert is_plausible(full, (480, 640), min_area_ratio=0.99)
