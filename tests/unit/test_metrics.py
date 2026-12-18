from __future__ import annotations

import math

import numpy as np
import pytest

from docscan.evaluation.metrics import mean_corner_error, polygon_iou
from docscan.types import Quad


def quad(*points: tuple[float, float]) -> Quad:
    return Quad(np.array(points, dtype=np.float32))


SQUARE = quad((0, 0), (100, 0), (100, 100), (0, 100))


def test_iou_of_identical_quads_is_one() -> None:
    assert polygon_iou(SQUARE, SQUARE) == pytest.approx(1.0)


def test_iou_of_disjoint_quads_is_zero() -> None:
    far = quad((200, 200), (300, 200), (300, 300), (200, 300))
    assert polygon_iou(SQUARE, far) == 0.0


def test_iou_of_half_overlap() -> None:
    shifted = quad((50, 0), (150, 0), (150, 100), (50, 100))
    assert polygon_iou(SQUARE, shifted) == pytest.approx(50 / 150)


def test_iou_of_contained_quad() -> None:
    inner = quad((25, 25), (75, 25), (75, 75), (25, 75))
    assert polygon_iou(SQUARE, inner) == pytest.approx(0.25)


def test_skewed_quad_with_the_same_bounding_box_scores_below_one() -> None:
    # Same axis-aligned bounding box as SQUARE, so bounding-box IoU would say 1.0.
    skewed = quad((0, 0), (100, 30), (100, 100), (0, 70))
    assert polygon_iou(SQUARE, skewed) < 0.9


def test_iou_is_symmetric() -> None:
    other = quad((10, 5), (120, 15), (110, 95), (5, 90))
    assert polygon_iou(SQUARE, other) == pytest.approx(polygon_iou(other, SQUARE))


def test_iou_of_degenerate_quad_is_zero() -> None:
    line = quad((0, 0), (10, 10), (20, 20), (30, 30))
    assert polygon_iou(SQUARE, line) == 0.0


def test_mean_corner_error_in_pixels() -> None:
    moved = Quad(SQUARE.points + np.array([3, 4], np.float32))
    assert mean_corner_error(SQUARE, moved) == pytest.approx(5.0)


def test_mean_corner_error_normalized_by_image_diagonal() -> None:
    moved = Quad(SQUARE.points + np.array([3, 4], np.float32))
    assert mean_corner_error(SQUARE, moved, (300, 400)) == pytest.approx(5.0 / 500)


def test_mean_corner_error_averages_corners() -> None:
    one_corner_off = quad((0, 0), (100, 0), (100, 100), (0, 120))
    assert mean_corner_error(SQUARE, one_corner_off) == pytest.approx(20 / 4)
    assert mean_corner_error(SQUARE, one_corner_off, (100, 100)) == pytest.approx(
        5 / math.hypot(100, 100)
    )
