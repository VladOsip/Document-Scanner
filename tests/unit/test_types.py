from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from docscan.types import (
    FAIL,
    PASS,
    WARN,
    Detection,
    Quad,
    QualityReport,
    Thresholds,
    worst_verdict,
)

SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_quad_stores_float32_4x2_points() -> None:
    quad = Quad(np.array(SQUARE))
    assert quad.points.shape == (4, 2)
    assert quad.points.dtype == np.float32


@pytest.mark.parametrize("bad", [[[0, 0], [1, 1], [2, 2]], [[0, 0]] * 5, [1, 2, 3]])
def test_quad_rejects_wrong_number_of_points(bad: list[object]) -> None:
    with pytest.raises(ValueError):
        Quad(np.array(bad))


def test_quad_is_immutable() -> None:
    quad = Quad(np.array(SQUARE))
    with pytest.raises(FrozenInstanceError):
        quad.points = np.zeros((4, 2), np.float32)  # type: ignore[misc]
    with pytest.raises(ValueError):
        quad.points[0, 0] = 99


def test_quad_does_not_alias_the_input_array() -> None:
    source = np.array(SQUARE, dtype=np.float32)
    quad = Quad(source)
    source[0, 0] = 99
    assert quad.points[0, 0] == 0


def test_quad_scaled_multiplies_every_coordinate() -> None:
    np.testing.assert_allclose(Quad(np.array(SQUARE)).scaled(2.5).points, np.array(SQUARE) * 2.5)


def test_detection_scaled_keeps_stage_and_fallback_flag() -> None:
    detection = Detection(Quad(np.array(SQUARE)), "adaptive", is_fallback=True)
    scaled = detection.scaled(2)
    assert scaled.stage == "adaptive"
    assert scaled.is_fallback is True
    np.testing.assert_allclose(scaled.quad.points, np.array(SQUARE) * 2)


def test_worst_verdict_orders_pass_warn_fail() -> None:
    assert worst_verdict(PASS, PASS) == PASS
    assert worst_verdict(PASS, WARN) == WARN
    assert worst_verdict(WARN, FAIL, PASS) == FAIL
    assert worst_verdict() == PASS


def test_quality_report_to_dict_is_json_serializable_with_documented_keys() -> None:
    report = QualityReport(
        blur_score=np.float64(182.4123),  # type: ignore[arg-type]
        glare_ratio=0.0112,
        area_ratio=0.64,
        detection_stage="adaptive",
        verdicts={"blur": PASS, "glare": PASS, "area": PASS},
        overall=PASS,
    )
    data = json.loads(json.dumps(report.to_dict()))
    assert data == {
        "blur_score": 182.41,
        "glare_ratio": 0.0112,
        "area_ratio": 0.64,
        "detection_stage": "adaptive",
        "verdicts": {"blur": "pass", "glare": "pass", "area": "pass"},
        "overall": "pass",
    }


def test_threshold_defaults_are_ordered_sensibly() -> None:
    t = Thresholds()
    assert t.blur_fail < t.blur_warn
    assert t.glare_warn < t.glare_fail
    assert t.min_detection_area_ratio < t.min_area_ratio
