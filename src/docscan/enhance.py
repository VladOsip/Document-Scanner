"""Output enhancement modes: interchangeable strategies selected by ``--mode``."""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from docscan.imaging import odd, to_gray
from docscan.types import Image


class Enhancer(Protocol):
    def apply(self, warped: Image) -> Image: ...


class ColorEnhancer:
    """Mode ``color``: the rectified image, unchanged."""

    def apply(self, warped: Image) -> Image:
        return warped.copy()


class GrayEnhancer:
    """Mode ``gray``: plain grayscale."""

    def apply(self, warped: Image) -> Image:
        return to_gray(warped).copy()


def flatten_illumination(gray: Image, kernel_fraction: float = 0.06) -> Image:
    """Divide by a large-kernel blur of the page to cancel shadows and vignetting.

    The blur estimates the background brightness at each pixel; dividing by it
    leaves the paper near-uniform white and keeps ink dark.
    """
    sigma = max(3.0, kernel_fraction * max(gray.shape))
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    flattened = cv2.divide(gray, np.maximum(background, 1), scale=255)
    return np.asarray(flattened, dtype=np.uint8)


class BinaryEnhancer:
    """Mode ``bw``: illumination division, then adaptive threshold."""

    def __init__(self, block_fraction: float = 0.04, offset: float = 10.0) -> None:
        self._block_fraction = block_fraction
        self._offset = offset

    def apply(self, warped: Image) -> Image:
        flat = flatten_illumination(to_gray(warped))
        block = odd(self._block_fraction * max(flat.shape), minimum=11)
        binary = cv2.adaptiveThreshold(
            flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, self._offset
        )
        return np.asarray(binary, dtype=np.uint8)


class OtsuEnhancer:
    """Global Otsu threshold. Kept only as a comparison baseline for the evaluation
    write-up; it is not registered as a CLI mode."""

    def apply(self, warped: Image) -> Image:
        _, binary = cv2.threshold(to_gray(warped), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return np.asarray(binary, dtype=np.uint8)
