"""Debug output for ``--debug-dir``: what the pipeline saw and what it produced."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from docscan.image_io import save_image
from docscan.types import Image, ScanResult


def detection_overlay(original: Image, result: ScanResult) -> Image:
    """The original photo with the detected quad and stage name drawn on it."""
    canvas = original.copy() if original.ndim == 3 else cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    color = (0, 165, 255) if result.detection.is_fallback else (0, 200, 0)
    thickness = max(2, round(max(canvas.shape[:2]) / 400))
    points = np.round(result.detection.quad.points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [points], isClosed=True, color=color, thickness=thickness)
    for index, (x, y) in enumerate(points.reshape(-1, 2)):
        cv2.circle(canvas, (int(x), int(y)), thickness * 3, color, -1)
        label = ("TL", "TR", "BR", "BL")[index]
        cv2.putText(canvas, label, (int(x) + 8, int(y) + 8), cv2.FONT_HERSHEY_SIMPLEX,
                    thickness * 0.4, color, max(1, thickness // 2))
    cv2.putText(canvas, f"stage: {result.detection.stage}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, thickness * 0.4, color, max(1, thickness // 2))
    return np.asarray(canvas, dtype=np.uint8)


def write_debug_images(directory: str | Path, original: Image, result: ScanResult) -> list[Path]:
    directory = Path(directory)
    return [
        save_image(directory / "1_detection.png", detection_overlay(original, result)),
        save_image(directory / "2_output.png", result.image),
    ]
