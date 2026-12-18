from __future__ import annotations

import cv2
import numpy as np

from docscan.geometry import output_size
from docscan.types import Quad
from docscan.warp import warp_to_rectangle
from factories import SyntheticDocument, make_document, rotated_rectangle


def _round_trip_error(document: SyntheticDocument) -> float:
    warped = warp_to_rectangle(document.image, document.quad)
    th, tw = document.texture.shape[:2]
    resized = cv2.resize(warped, (tw, th), interpolation=cv2.INTER_AREA)
    # Compare at a smoothed scale: resampling twice cannot preserve 1-px ink edges exactly.
    a = cv2.GaussianBlur(resized, (0, 0), 1.5).astype(np.float32)
    b = cv2.GaussianBlur(document.texture, (0, 0), 1.5).astype(np.float32)
    return float(np.abs(a - b).mean())


def test_round_trip_recovers_the_flat_texture(easy_document: SyntheticDocument) -> None:
    assert _round_trip_error(easy_document) < 8.0


def test_round_trip_on_a_rotated_document() -> None:
    document = make_document(corners=rotated_rectangle((320, 240), 280, 360, 20))
    assert _round_trip_error(document) < 8.0


def test_wrong_quad_does_not_round_trip(easy_document: SyntheticDocument) -> None:
    wrong = SyntheticDocument(
        easy_document.image, Quad(easy_document.quad.points + 40), easy_document.texture
    )
    assert _round_trip_error(wrong) > 2 * _round_trip_error(easy_document)


def test_output_has_the_size_derived_from_the_quad(easy_document: SyntheticDocument) -> None:
    warped = warp_to_rectangle(easy_document.image, easy_document.quad)
    width, height = output_size(easy_document.quad)
    assert warped.shape == (height, width, 3)
    assert warped.dtype == np.uint8


def test_warp_keeps_grayscale_images_single_channel(easy_document: SyntheticDocument) -> None:
    gray = cv2.cvtColor(easy_document.image, cv2.COLOR_BGR2GRAY)
    assert warp_to_rectangle(gray, easy_document.quad).ndim == 2


def test_axis_aligned_quad_is_a_plain_crop() -> None:
    image = np.arange(100 * 100, dtype=np.uint32).reshape(100, 100).astype(np.uint8)
    crop = Quad(np.array([[10, 20], [60, 20], [60, 70], [10, 70]], np.float32))
    np.testing.assert_array_equal(warp_to_rectangle(image, crop), image[20:71, 10:61])


def test_whole_image_quad_reproduces_the_image_exactly(easy_document: SyntheticDocument) -> None:
    from docscan.geometry import whole_image_quad

    image = easy_document.image
    np.testing.assert_array_equal(warp_to_rectangle(image, whole_image_quad(image.shape)), image)
