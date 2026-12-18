"""Reading and writing image files (edge of the system).

Uses imdecode/imencode via numpy so non-ASCII Windows paths work.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from docscan.errors import InvalidImageError
from docscan.types import Image


def load_image(path: str | Path) -> Image:
    path = Path(path)
    if not path.is_file():
        raise InvalidImageError(f"no such file: {path}")
    try:
        raw = np.fromfile(path, dtype=np.uint8)
    except OSError as exc:
        raise InvalidImageError(f"cannot read {path}: {exc}") from exc
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if image is None:
        raise InvalidImageError(f"not a readable image: {path}")
    return np.asarray(image, dtype=np.uint8)


def save_image(path: str | Path, image: Image) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = path.suffix or ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise OSError(f"could not encode image as {extension}")
    encoded.tofile(path)
    return path
