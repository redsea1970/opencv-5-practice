"""Image stitching utilities for panorama creation."""

from collections.abc import Sequence

import cv2
import numpy as np


def stitch_images(images: Sequence[np.ndarray]) -> np.ndarray:
    """Stitch two or more images into a panorama."""
    if not isinstance(images, (list, tuple)):
        raise ValueError("Images must be provided as a list or tuple")

    if len(images) < 2:
        raise ValueError("At least two images are required")

    for image in images:
        if image is None or image.size == 0:
            raise ValueError("Images must not be empty")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Images must have 3 color channels")

        if image.dtype != np.uint8:
            raise ValueError("Images must have uint8 dtype")

    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, panorama = stitcher.stitch(list(images))

    if status != cv2.Stitcher_OK or panorama is None:
        raise RuntimeError(
            f"Could not stitch images. OpenCV status: {status}"
        )

    return panorama