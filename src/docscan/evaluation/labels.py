"""Hand-labeled ground truth: ``data/labeled/corners.json``.

Format (one entry per photo, corners in original image pixels, any order)::

    {
      "receipt_01.jpg": {
        "corners": [[412, 233], [1630, 260], [1702, 2890], [380, 2850]],
        "tags": ["shadow", "clutter"],
        "quality": "good"
      },
      "letter_02.jpg": [[...], [...], [...], [...]]
    }

``tags`` (optional): shadow, glare, clutter, low_contrast, crumpled, ...
``quality`` (optional): "good" | "bad", judged by eye, used to calibrate thresholds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docscan.geometry import order_corners
from docscan.types import Quad

KNOWN_QUALITY_LABELS = ("good", "bad")


@dataclass(frozen=True)
class LabeledPhoto:
    filename: str
    corners: Quad
    tags: tuple[str, ...] = ()
    quality: str | None = None


def _parse_entry(filename: str, entry: Any) -> LabeledPhoto:
    if isinstance(entry, list):
        entry = {"corners": entry}
    if not isinstance(entry, dict) or "corners" not in entry:
        raise ValueError(f"{filename}: expected a corners list or an object with 'corners'")
    try:
        corners = Quad(order_corners(entry["corners"]))
    except ValueError as exc:
        raise ValueError(f"{filename}: {exc}") from exc
    quality = entry.get("quality")
    if quality is not None and quality not in KNOWN_QUALITY_LABELS:
        raise ValueError(f"{filename}: quality must be one of {KNOWN_QUALITY_LABELS}")
    return LabeledPhoto(filename, corners, tuple(entry.get("tags", ())), quality)


def parse_labels(data: dict[str, Any]) -> list[LabeledPhoto]:
    return [_parse_entry(name, data[name]) for name in sorted(data)]


def load_labels(path: str | Path) -> list[LabeledPhoto]:
    """Load and validate a corners.json file, sorted by filename."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be an object mapping filename -> corners")
    return parse_labels(data)
