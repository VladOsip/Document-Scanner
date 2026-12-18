"""Perspective rectification. A function, not a class: there is one sensible way to do it."""

from __future__ import annotations

import cv2
import numpy as np

from docscan.geometry import output_size
from docscan.types import Image, Quad


def warp_to_rectangle(image: Image, quad: Quad) -> Image:
    """Map ``quad`` (TL, TR, BR, BL) onto an upright rectangle sized from its own edges."""
    width, height = output_size(quad)
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(quad.points.astype(np.float32), destination)
    warped = cv2.warpPerspective(
        image,
        homography,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.asarray(warped, dtype=np.uint8)
