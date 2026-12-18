"""Domain types: plain, frozen data shared by every pipeline stage.

Pure core: depends on numpy only. No OpenCV, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
"""An 8-bit image: (H, W) grayscale or (H, W, 3) BGR."""

Points = NDArray[np.float32]
"""A (4, 2) float32 array of x, y coordinates."""

WHOLE_IMAGE_STAGE = "whole_image"

PASS = "pass"
WARN = "warn"
FAIL = "fail"
_SEVERITY = {PASS: 0, WARN: 1, FAIL: 2}


def worst_verdict(*verdicts: str) -> str:
    """Return the most severe of the given verdicts (pass < warn < fail)."""
    return max(verdicts, key=_SEVERITY.__getitem__, default=PASS)


@dataclass(frozen=True, eq=False)
class Quad:
    """Four corners, ordered TL, TR, BR, BL (ordering is done by geometry.order_corners)."""

    points: Points

    def __post_init__(self) -> None:
        pts = np.array(self.points, dtype=np.float32).reshape(-1, 2)
        if pts.shape != (4, 2):
            raise ValueError(f"a Quad needs exactly 4 (x, y) points, got shape {pts.shape}")
        pts.setflags(write=False)
        object.__setattr__(self, "points", pts)

    def scaled(self, factor: float) -> Quad:
        """Return a copy with every coordinate multiplied by ``factor``."""
        return Quad(self.points * np.float32(factor))

    def tolist(self) -> list[list[float]]:
        return [[float(x), float(y)] for x, y in self.points]

    def __repr__(self) -> str:
        return f"Quad({self.tolist()})"


@dataclass(frozen=True)
class Detection:
    """A quad plus the name of the detector stage that found it."""

    quad: Quad
    stage: str
    is_fallback: bool = False

    def scaled(self, factor: float) -> Detection:
        return Detection(self.quad.scaled(factor), self.stage, self.is_fallback)


@dataclass(frozen=True)
class Thresholds:
    """Every tunable number in one place. Defaults are placeholders until calibrated
    against the labeled set (see docs/calibration.md)."""

    blur_warn: float = 100.0
    blur_fail: float = 40.0
    glare_warn: float = 0.02
    glare_fail: float = 0.08
    min_area_ratio: float = 0.15
    """Quality: a document covering less of the frame than this gets an area ``fail``."""
    min_detection_area_ratio: float = 0.05
    """Detection: candidate quads smaller than this are rejected as implausible.

    Deliberately lower than ``min_area_ratio`` so a small-but-real document is still
    found and then *reported* as too small, rather than silently replaced by the
    whole-image fallback."""


@dataclass(frozen=True)
class QualityReport:
    blur_score: float
    glare_ratio: float
    area_ratio: float
    detection_stage: str
    verdicts: dict[str, str]
    overall: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "blur_score": round(float(self.blur_score), 2),
            "glare_ratio": round(float(self.glare_ratio), 4),
            "area_ratio": round(float(self.area_ratio), 4),
            "detection_stage": self.detection_stage,
            "verdicts": dict(self.verdicts),
            "overall": self.overall,
        }


@dataclass(frozen=True)
class ScanResult:
    image: Image
    detection: Detection
    report: QualityReport
