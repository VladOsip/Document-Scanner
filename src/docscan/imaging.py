"""Small shared image helpers used by more than one pipeline stage."""

from __future__ import annotations

import cv2
import numpy as np

from docscan.types import Image


def to_gray(image: Image) -> Image:
    """Return a 2-D uint8 grayscale view of a gray, BGR or BGRA image."""
    if image.ndim == 2:
        return image
    channels = image.shape[2]
    if channels == 1:
        return np.asarray(image[:, :, 0], dtype=np.uint8)
    code = cv2.COLOR_BGRA2GRAY if channels == 4 else cv2.COLOR_BGR2GRAY
    return np.asarray(cv2.cvtColor(image, code), dtype=np.uint8)


def odd(value: float, minimum: int = 3) -> int:
    """Round to the nearest odd integer >= minimum (kernel and block sizes)."""
    n = max(minimum, round(value))
    return n if n % 2 == 1 else n + 1
