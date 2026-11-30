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



def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an image to the given dimensions."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")

    return cv2.resize(image, (width, height))


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def split_color_channels(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a BGR image into blue, green, and red channels."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    blue, green, red = cv2.split(image)
    return blue, green, red


def detect_edges(
    image: np.ndarray,
    threshold1: int = 100,
    threshold2: int = 200,
) -> np.ndarray:
    """Detect image edges using the Canny algorithm."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if threshold1 < 0 or threshold2 < 0 or threshold1 >= threshold2:
        raise ValueError("Thresholds must be non-negative and threshold1 < threshold2")

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(grayscale, threshold1, threshold2)
