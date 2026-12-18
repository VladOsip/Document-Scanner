from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from docscan.evaluation.calibration import separating_threshold
from docscan.evaluation.labels import load_labels, parse_labels

CORNERS = [[10, 10], [110, 12], [108, 210], [8, 205]]


# --------------------------------------------------------------------------- labels


def test_load_labels_reads_full_entries(tmp_path: Path) -> None:
    path = tmp_path / "corners.json"
    path.write_text(json.dumps({
        "b.jpg": {"corners": CORNERS, "tags": ["shadow"], "quality": "bad"},
        "a.jpg": CORNERS,
    }))
    photos = load_labels(path)
    assert [p.filename for p in photos] == ["a.jpg", "b.jpg"]
    assert photos[0].tags == () and photos[0].quality is None
    assert photos[1].tags == ("shadow",) and photos[1].quality == "bad"


def test_labels_are_reordered_to_tl_tr_br_bl() -> None:
    shuffled = [CORNERS[2], CORNERS[0], CORNERS[3], CORNERS[1]]
    (photo,) = parse_labels({"x.jpg": shuffled})
    np.testing.assert_allclose(photo.corners.points, CORNERS)


@pytest.mark.parametrize("entry", [
    {"tags": ["x"]},
    [[0, 0], [1, 1], [2, 2]],
    {"corners": CORNERS, "quality": "meh"},
    "nonsense",
])
def test_invalid_label_entries_are_rejected_with_the_filename(entry: object) -> None:
    with pytest.raises(ValueError, match=r"bad\.jpg"):
        parse_labels({"bad.jpg": entry})


def test_load_labels_rejects_non_object_top_level(tmp_path: Path) -> None:
    path = tmp_path / "corners.json"
    path.write_text("[]")
    with pytest.raises(ValueError):
        load_labels(path)


# --------------------------------------------------------------------------- calibration


def test_separating_threshold_for_higher_is_better_metric() -> None:
    blur = [20, 35, 50, 150, 200, 400]
    good = [False, False, False, True, True, True]
    cutoff = separating_threshold(blur, good, higher_is_better=True)
    assert 50 < cutoff.threshold < 150
    assert cutoff.accuracy == 1.0
    assert (cutoff.n_good, cutoff.n_bad) == (3, 3)


def test_separating_threshold_for_lower_is_better_metric() -> None:
    glare = [0.0, 0.01, 0.015, 0.09, 0.2]
    good = [True, True, True, False, False]
    cutoff = separating_threshold(glare, good, higher_is_better=False)
    assert 0.015 < cutoff.threshold < 0.09
    assert cutoff.accuracy == 1.0


def test_separating_threshold_with_overlap_maximizes_accuracy() -> None:
    values = [10, 20, 30, 40, 50, 60]
    good = [False, False, True, False, True, True]
    cutoff = separating_threshold(values, good, higher_is_better=True)
    assert cutoff.accuracy == pytest.approx(5 / 6)


def test_separating_threshold_needs_both_classes() -> None:
    with pytest.raises(ValueError):
        separating_threshold([1, 2], [True, True], higher_is_better=True)
    with pytest.raises(ValueError):
        separating_threshold([1, 2], [True], higher_is_better=True)
