"""Quality metrics (pure functions) and the one assembler that turns them into verdicts.

Blur and glare are measured on the *warped document*, not the full photo, so a
sharp table cannot hide a blurry receipt. Thresholds are always injected.
"""

from __future__ import annotations

import cv2
import numpy as np

from docscan.geometry import polygon_area
from docscan.imaging import to_gray
from docscan.types import (
    FAIL,
    PASS,
    WARN,
    WHOLE_IMAGE_STAGE,
    Image,
    Quad,
    QualityReport,
    Thresholds,
    worst_verdict,
)


def blur_score(gray: Image) -> float:
    """Variance of the Laplacian. Higher is sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def glare_ratio(gray: Image, level: int = 250) -> float:
    """Fraction of pixels at or above ``level`` (clipped highlights)."""
    if gray.size == 0:
        return 0.0
    return float(np.count_nonzero(gray >= level)) / float(gray.size)


def area_ratio(quad: Quad, image_shape: tuple[int, ...]) -> float:
    """Fraction of the original frame covered by the document quad."""
    height, width = image_shape[:2]
    return polygon_area(quad) / float(height * width) if height * width else 0.0


def _higher_is_better(value: float, warn_below: float, fail_below: float) -> str:
    if value < fail_below:
        return FAIL
    if value < warn_below:
        return WARN
    return PASS


def _lower_is_better(value: float, warn_above: float, fail_above: float) -> str:
    if value > fail_above:
        return FAIL
    if value > warn_above:
        return WARN
    return PASS


def assess(
    warped: Image,
    quad: Quad,
    image_shape: tuple[int, ...],
    stage: str,
    thresholds: Thresholds,
    *,
    is_fallback: bool | None = None,
) -> QualityReport:
    """Measure the scan and attach pass/warn/fail verdicts.

    A whole-image fallback never reports better than ``warn``: we did not find
    the document, so we cannot vouch for the result.
    """
    gray = to_gray(warped)
    blur = blur_score(gray)
    glare = glare_ratio(gray)
    area = area_ratio(quad, image_shape)

    verdicts = {
        "blur": _higher_is_better(blur, thresholds.blur_warn, thresholds.blur_fail),
        "glare": _lower_is_better(glare, thresholds.glare_warn, thresholds.glare_fail),
        "area": FAIL if area < thresholds.min_area_ratio else PASS,
    }
    overall = worst_verdict(*verdicts.values())
    fallback = (stage == WHOLE_IMAGE_STAGE) if is_fallback is None else is_fallback
    if fallback:
        overall = worst_verdict(overall, WARN)

    return QualityReport(
        blur_score=blur,
        glare_ratio=glare,
        area_ratio=area,
        detection_stage=stage,
        verdicts=verdicts,
        overall=overall,
    )
