"""Opt-in evaluation over the real labeled photos in data/labeled/.

    pytest -m eval -s

Skipped until data/labeled/corners.json lists at least one photo.
"""

from __future__ import annotations

import json

import pytest

from conftest import PROJECT_ROOT
from docscan.evaluation.runner import format_stage_table, format_summary_table, run_configurations

LABELED_DIR = PROJECT_ROOT / "data" / "labeled"

pytestmark = pytest.mark.eval


def _has_labels() -> bool:
    path = LABELED_DIR / "corners.json"
    return path.is_file() and bool(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.skipif(not _has_labels(), reason="no labeled photos in data/labeled/corners.json")
def test_labeled_set_results_table() -> None:
    summaries, per_photo = run_configurations(LABELED_DIR)
    print()
    print(format_summary_table(summaries))
    print()
    print(format_stage_table(per_photo["Full chain"]))

    by_name = {s.name: s for s in summaries}
    assert by_name["Full chain"].n_photos > 0
    # The design's central claim: fallbacks add coverage, they never cost it.
    assert by_name["Full chain"].success_rate >= by_name["Canny alone"].success_rate
