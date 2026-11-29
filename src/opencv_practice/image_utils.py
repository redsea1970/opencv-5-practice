"""Basic image operations using OpenCV."""

import cv2
import numpy as np


def create_blank_image(
    width: int,
    height: int,
    color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Create a blank BGR image with the given dimensions and color."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = color
    return image


def get_image_info(image: np.ndarray) -> dict[str, object]:
    """Return basic information about an image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    height, width = image.shape[:2]

    return {
        "width": width,
        "height": height,
        "channels": 1 if image.ndim == 2 else image.shape[2],
        "dtype": str(image.dtype),
    }


def save_image(path: str, image: np.ndarray) -> bool:
    """Save an image to disk."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    return cv2.imwrite(path, image)


def load_image(path: str) -> np.ndarray:
    """Load an image from disk."""
    image = cv2.imread(path)

    if image is None:
        raise FileNotFoundError(f"Unable to load image: {path}")

    return image
