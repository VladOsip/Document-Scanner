"""Run a Scanner over the labeled set and build the results tables.

Reuses the exact Scanner and detector chain the CLI uses: what is measured is what ships.

    docscan-eval data/labeled [--iou 0.9] [--csv per_photo.csv]
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from docscan.evaluation.calibration import separating_threshold
from docscan.evaluation.labels import LabeledPhoto, load_labels
from docscan.evaluation.metrics import mean_corner_error, polygon_iou
from docscan.factory import EVALUATION_CONFIGURATIONS, default_scanner
from docscan.image_io import load_image
from docscan.scanner import Scanner

DEFAULT_IOU_THRESHOLD = 0.9


@dataclass(frozen=True)
class PhotoResult:
    filename: str
    stage: str
    is_fallback: bool
    iou: float
    corner_error: float
    blur_score: float
    glare_ratio: float
    overall: str
    tags: tuple[str, ...] = ()
    quality_label: str | None = None


@dataclass(frozen=True)
class ConfigurationSummary:
    name: str
    n_photos: int
    success_rate: float
    mean_corner_error: float
    stage_counts: dict[str, int] = field(default_factory=dict)


def evaluate(
    scanner: Scanner, photos: Iterable[LabeledPhoto], image_dir: Path
) -> list[PhotoResult]:
    results = []
    for photo in photos:
        image = load_image(image_dir / photo.filename)
        result = scanner.scan(image)
        found = result.detection.quad
        results.append(
            PhotoResult(
                filename=photo.filename,
                stage=result.detection.stage,
                is_fallback=result.detection.is_fallback,
                iou=polygon_iou(found, photo.corners),
                corner_error=mean_corner_error(found, photo.corners, image.shape[:2]),
                blur_score=result.report.blur_score,
                glare_ratio=result.report.glare_ratio,
                overall=result.report.overall,
                tags=photo.tags,
                quality_label=photo.quality,
            )
        )
    return results


def summarize(
    name: str, results: Sequence[PhotoResult], iou_threshold: float = DEFAULT_IOU_THRESHOLD
) -> ConfigurationSummary:
    n = len(results)
    if n == 0:
        return ConfigurationSummary(name, 0, 0.0, 0.0, {})
    successes = sum(r.iou >= iou_threshold for r in results)
    return ConfigurationSummary(
        name=name,
        n_photos=n,
        success_rate=successes / n,
        mean_corner_error=sum(r.corner_error for r in results) / n,
        stage_counts=dict(Counter(r.stage for r in results)),
    )


def run_configurations(
    labeled_dir: Path,
    configurations: Mapping[str, Sequence[str]] = EVALUATION_CONFIGURATIONS,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> tuple[list[ConfigurationSummary], dict[str, list[PhotoResult]]]:
    photos = load_labels(labeled_dir / "corners.json")
    summaries, per_photo = [], {}
    for name, stages in configurations.items():
        results = evaluate(default_scanner(stages=stages), photos, labeled_dir)
        summaries.append(summarize(name, results, iou_threshold))
        per_photo[name] = results
    return summaries, per_photo


# --------------------------------------------------------------------------- reporting


def format_summary_table(
    summaries: Sequence[ConfigurationSummary], iou_threshold: float = DEFAULT_IOU_THRESHOLD
) -> str:
    lines = [
        f"| Configuration | Success rate (IoU >= {iou_threshold:g}) | Mean corner error |",
        "|---|---|---|",
    ]
    for s in summaries:
        lines.append(f"| {s.name} | {s.success_rate:.0%} ({s.n_photos} photos) "
                     f"| {s.mean_corner_error:.2%} of diagonal |")
    return "\n".join(lines)


def format_stage_table(results: Sequence[PhotoResult]) -> str:
    """Which stage rescued which photo (the README's per-photo table)."""
    lines = ["| Photo | Tags | Stage | IoU | Corner error | Overall |", "|---|---|---|---|---|---|"]
    for r in results:
        tags = ", ".join(r.tags) or "-"
        lines.append(f"| {r.filename} | {tags} | {r.stage} | {r.iou:.3f} "
                     f"| {r.corner_error:.2%} | {r.overall} |")
    return "\n".join(lines)


def format_calibration(results: Sequence[PhotoResult]) -> str:
    labeled = [r for r in results if r.quality_label is not None]
    good = [r.quality_label == "good" for r in labeled]
    if not labeled or all(good) or not any(good):
        return "Calibration: needs photos labeled both quality=good and quality=bad."
    blur = separating_threshold([r.blur_score for r in labeled], good, higher_is_better=True)
    glare = separating_threshold([r.glare_ratio for r in labeled], good, higher_is_better=False)
    return (
        f"Calibration over {len(labeled)} eye-labeled photos "
        f"({blur.n_good} good, {blur.n_bad} bad):\n"
        f"  blur cutoff  {blur.threshold:.1f}  (accuracy {blur.accuracy:.0%})\n"
        f"  glare cutoff {glare.threshold:.4f}  (accuracy {glare.accuracy:.0%})"
    )


def write_csv(path: Path, results: Sequence[PhotoResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PhotoResult.__dataclass_fields__))
        writer.writeheader()
        for r in results:
            row = asdict(r)
            row["tags"] = ";".join(r.tags)
            writer.writerow(row)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docscan-eval", description=__doc__)
    parser.add_argument("labeled_dir", nargs="?", type=Path, default=Path("data/labeled"))
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument("--csv", type=Path, help="write full-chain per-photo metrics here")
    args = parser.parse_args(argv)

    labels_path = args.labeled_dir / "corners.json"
    if not labels_path.is_file():
        print(f"error: {labels_path} not found", file=sys.stderr)
        return 2
    try:
        summaries, per_photo = run_configurations(args.labeled_dir, iou_threshold=args.iou)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not summaries or summaries[0].n_photos == 0:
        print(f"error: {labels_path} contains no labeled photos", file=sys.stderr)
        return 2

    full = per_photo[summaries[-1].name]
    print(format_summary_table(summaries, args.iou))
    print()
    print(format_stage_table(full))
    print()
    print(format_calibration(full))
    if args.csv:
        write_csv(args.csv, full)
    return 0


if __name__ == "__main__":
    sys.exit(main())
