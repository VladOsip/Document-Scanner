"""The composition root: the only module that knows the concrete classes.

Adding a detector or enhancer = write one class, register it here. Scanner is untouched.
"""

from __future__ import annotations

from collections.abc import Sequence

from docscan.detection import (
    AdaptiveThresholdDetector,
    CannyContourDetector,
    ConvexHullDetector,
    DetectorChain,
    QuadDetector,
    WholeImageFallback,
)
from docscan.enhance import BinaryEnhancer, ColorEnhancer, Enhancer, GrayEnhancer
from docscan.scanner import Scanner
from docscan.types import Thresholds

MODES: tuple[str, ...] = ("color", "gray", "bw")

DEFAULT_STAGES: tuple[str, ...] = ("canny", "adaptive", "hull")

# Configurations compared by the evaluation harness (design doc, section 8.3).
EVALUATION_CONFIGURATIONS: dict[str, tuple[str, ...]] = {
    "Canny alone": ("canny",),
    "+ adaptive threshold": ("canny", "adaptive"),
    "+ convex hull": ("canny", "hull"),
    "Full chain": DEFAULT_STAGES,
}


def _make_detector(stage: str) -> QuadDetector:
    if stage == "canny":
        return CannyContourDetector()
    if stage == "adaptive":
        return AdaptiveThresholdDetector()
    if stage == "hull":
        return ConvexHullDetector()
    raise ValueError(f"unknown detector stage {stage!r} (known: {', '.join(DEFAULT_STAGES)})")


def build_chain(
    stages: Sequence[str] = DEFAULT_STAGES, thresholds: Thresholds | None = None
) -> DetectorChain:
    thresholds = thresholds or Thresholds()
    return DetectorChain(
        [_make_detector(stage) for stage in stages],
        fallback=WholeImageFallback(),
        min_area_ratio=thresholds.min_detection_area_ratio,
    )


def default_enhancers() -> dict[str, Enhancer]:
    return {"color": ColorEnhancer(), "gray": GrayEnhancer(), "bw": BinaryEnhancer()}


def default_scanner(
    thresholds: Thresholds | None = None,
    *,
    stages: Sequence[str] = DEFAULT_STAGES,
    max_side: int = 1000,
) -> Scanner:
    thresholds = thresholds or Thresholds()
    return Scanner(
        detector=build_chain(stages, thresholds),
        enhancers=default_enhancers(),
        thresholds=thresholds,
        max_side=max_side,
    )
