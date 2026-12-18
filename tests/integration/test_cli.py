from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest

from docscan.cli import EXIT_INVALID_INPUT, EXIT_OK, EXIT_STRICT_FAIL, main
from factories import SyntheticDocument, add_blur

REPORT_KEYS = {"blur_score", "glare_ratio", "area_ratio", "detection_stage", "verdicts", "overall"}


@pytest.fixture
def photo(tmp_path: Path, easy_document: SyntheticDocument) -> Path:
    path = tmp_path / "photo.jpg"
    cv2.imwrite(str(path), easy_document.image)
    return path


@pytest.fixture
def blurry_photo(tmp_path: Path, easy_document: SyntheticDocument) -> Path:
    path = tmp_path / "blurry.png"
    cv2.imwrite(str(path), add_blur(easy_document.image, 6))
    return path


def test_writes_image_and_valid_json_report(photo: Path, tmp_path: Path) -> None:
    out, report = tmp_path / "scan.png", tmp_path / "out.json"
    code = main([str(photo), "--mode", "bw", "--out", str(out), "--report", str(report)])
    assert code == EXIT_OK
    image = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert image is not None and image.ndim == 2
    data = json.loads(report.read_text())
    assert set(data) == REPORT_KEYS
    assert data["detection_stage"] == "canny"
    assert data["overall"] == "pass"


def test_report_goes_to_stdout_by_default(
    photo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(photo)]) == EXIT_OK
    assert set(json.loads(capsys.readouterr().out)) == REPORT_KEYS
    assert (photo.parent / "photo_scan.png").is_file()


def test_debug_dir_receives_intermediate_images(photo: Path, tmp_path: Path) -> None:
    debug = tmp_path / "debug"
    assert main([str(photo), "--debug-dir", str(debug), "--report", str(tmp_path / "r.json")]) == 0
    assert sorted(p.name for p in debug.iterdir()) == ["1_detection.png", "2_output.png"]


def test_missing_file_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path / "nope.jpg")]) == EXIT_INVALID_INPUT
    assert "no such file" in capsys.readouterr().err


def test_non_image_file_exits_2(tmp_path: Path) -> None:
    path = tmp_path / "notes.jpg"
    path.write_text("this is not an image")
    assert main([str(path)]) == EXIT_INVALID_INPUT


def test_unknown_mode_exits_2(photo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(photo), "--mode", "sepia"]) == EXIT_INVALID_INPUT
    assert "sepia" in capsys.readouterr().err


def test_strict_on_a_failing_scan_exits_3(blurry_photo: Path, tmp_path: Path) -> None:
    report = tmp_path / "r.json"
    assert main([str(blurry_photo), "--strict", "--report", str(report)]) == EXIT_STRICT_FAIL
    assert json.loads(report.read_text())["overall"] == "fail"
    assert (blurry_photo.parent / "blurry_scan.png").is_file(), "scan is still produced"


def test_failing_scan_without_strict_exits_0(blurry_photo: Path, tmp_path: Path) -> None:
    assert main([str(blurry_photo), "--report", str(tmp_path / "r.json")]) == EXIT_OK


def test_strict_on_a_passing_scan_exits_0(photo: Path, tmp_path: Path) -> None:
    assert main([str(photo), "--strict", "--report", str(tmp_path / "r.json")]) == EXIT_OK


def test_handles_non_ascii_paths(tmp_path: Path, easy_document: SyntheticDocument) -> None:
    folder = tmp_path / "reçus été"
    folder.mkdir()
    photo = folder / "photo.png"
    ok, encoded = cv2.imencode(".png", easy_document.image)
    assert ok
    encoded.tofile(photo)
    assert main([str(photo), "--report", str(folder / "r.json")]) == EXIT_OK
    assert (folder / "photo_scan.png").is_file()
