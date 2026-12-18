"""The evaluation harness end to end, on a tiny synthetic labeled set."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import pytest

from docscan.evaluation.runner import (
    PhotoResult,
    format_calibration,
    format_stage_table,
    format_summary_table,
    main,
    run_configurations,
    summarize,
)
from factories import add_blur, low_contrast_document, make_document, rotated_rectangle


@pytest.fixture
def labeled_dir(tmp_path: Path) -> Path:
    samples = {
        "easy.png": (make_document(), ["clean"], "good"),
        "rotated.png": (make_document(corners=rotated_rectangle((320, 240), 300, 380, 20)),
                        [], "good"),
        # Faint ink has a low blur score too, so it gets no good/bad quality label.
        "low_contrast.png": (low_contrast_document(), ["low_contrast"], None),
    }
    labels: dict[str, dict[str, object]] = {}
    for name, (document, tags, quality) in samples.items():
        cv2.imwrite(str(tmp_path / name), document.image)
        labels[name] = {"corners": document.quad.tolist(), "tags": tags}
        if quality:
            labels[name]["quality"] = quality
    blurry = make_document(seed=3)
    # Blurry enough to look bad, still sharp enough for Canny to find the page.
    cv2.imwrite(str(tmp_path / "blurry.png"), add_blur(blurry.image, 3))
    labels["blurry.png"] = {"corners": blurry.quad.tolist(), "tags": ["blur"], "quality": "bad"}
    (tmp_path / "corners.json").write_text(json.dumps(labels))
    return tmp_path


def test_full_chain_beats_canny_alone_on_the_synthetic_set(labeled_dir: Path) -> None:
    summaries, per_photo = run_configurations(labeled_dir)
    by_name = {s.name: s for s in summaries}
    assert by_name["Canny alone"].success_rate == pytest.approx(3 / 4)
    assert by_name["Full chain"].success_rate == 1.0
    assert by_name["Full chain"].stage_counts == {"canny": 3, "adaptive": 1}
    stages = {r.filename: r.stage for r in per_photo["Full chain"]}
    assert stages["low_contrast.png"] == "adaptive"


def test_summarize_empty_results() -> None:
    assert summarize("x", []).n_photos == 0


def test_tables_render_as_markdown(labeled_dir: Path) -> None:
    summaries, per_photo = run_configurations(labeled_dir)
    table = format_summary_table(summaries)
    assert table.splitlines()[0].startswith("| Configuration |")
    assert "Full chain" in table
    stage_table = format_stage_table(per_photo["Full chain"])
    assert "low_contrast.png | low_contrast | adaptive" in stage_table


def test_calibration_suggests_a_blur_cutoff(labeled_dir: Path) -> None:
    _, per_photo = run_configurations(labeled_dir)
    text = format_calibration(per_photo["Full chain"])
    assert "blur cutoff" in text and "accuracy 100%" in text


def test_calibration_needs_both_labels() -> None:
    only_good = [PhotoResult("a", "canny", False, 1, 0, 100, 0, "pass", (), "good")]
    assert "needs photos" in format_calibration(only_good)


def test_main_prints_tables_and_writes_csv(
    labeled_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_csv = tmp_path / "out" / "per_photo.csv"
    assert main([str(labeled_dir), "--csv", str(out_csv)]) == 0
    printed = capsys.readouterr().out
    assert "Full chain" in printed and "Calibration" in printed
    with out_csv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert {"filename", "stage", "iou", "blur_score"} <= set(rows[0])


def test_main_without_labels_exits_2(tmp_path: Path) -> None:
    assert main([str(tmp_path)]) == 2


def test_main_with_empty_labels_exits_2(tmp_path: Path) -> None:
    (tmp_path / "corners.json").write_text("{}")
    assert main([str(tmp_path)]) == 2
