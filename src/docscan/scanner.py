"""The orchestrator. It owns the order of the steps and nothing else.

    load -> downscale -> detect quad -> scale up -> warp -> enhance -> assess
"""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from docscan.detection import DocumentLocator
from docscan.enhance import Enhancer
from docscan.errors import InvalidImageError, UnknownModeError
from docscan.quality import assess
from docscan.types import Image, ScanResult, Thresholds
from docscan.warp import warp_to_rectangle


def require_image(image: object) -> Image:
    """Reject anything that is not a non-empty 8-bit gray/BGR/BGRA array."""
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(f"expected a numpy image, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise InvalidImageError(f"expected an 8-bit image, got dtype {image.dtype}")
    if image.ndim not in (2, 3) or image.size == 0:
        raise InvalidImageError(f"expected a non-empty 2-D or 3-D image, got shape {image.shape}")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise InvalidImageError(f"unsupported channel count: {image.shape[2]}")
    return image


def downscale(image: Image, max_side: int) -> tuple[Image, float]:
    """Shrink so the longest side is at most ``max_side``. Returns (image, factor <= 1)."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image, 1.0
    factor = max_side / longest
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return np.asarray(small, dtype=np.uint8), factor


class Scanner:
    def __init__(
        self,
        detector: DocumentLocator,
        enhancers: Mapping[str, Enhancer],
        thresholds: Thresholds,
        max_side: int = 1000,
    ) -> None:
        if max_side < 1:
            raise ValueError("max_side must be positive")
        self._detector = detector
        self._enhancers = dict(enhancers)
        self._thresholds = thresholds
        self._max_side = max_side

    @property
    def modes(self) -> tuple[str, ...]:
        return tuple(self._enhancers)

    def scan(self, image: Image, mode: str = "color") -> ScanResult:
        enhancer = self._enhancer_for(mode)
        image = require_image(image)
        small, factor = downscale(image, self._max_side)
        detection = self._detector.detect_quad(small)
        detection = detection.scaled(1 / factor)
        warped = warp_to_rectangle(image, detection.quad)
        output = enhancer.apply(warped)
        report = assess(
            warped,
            detection.quad,
            image.shape[:2],
            detection.stage,
            self._thresholds,
            is_fallback=detection.is_fallback,
        )
        return ScanResult(output, detection, report)

    def _enhancer_for(self, mode: str) -> Enhancer:
        try:
            return self._enhancers[mode]
        except KeyError:
            known = ", ".join(sorted(self._enhancers)) or "none"
            raise UnknownModeError(f"unknown mode {mode!r} (known: {known})") from None
