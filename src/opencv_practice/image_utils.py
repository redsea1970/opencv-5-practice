"""Basic image operations using OpenCV."""

from pathlib import Path

import cv2
import numpy as np



def calculate_sobel_gradient(
    image: np.ndarray,
    kernel_size: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate horizontal and vertical Sobel gradients."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if (
        not isinstance(kernel_size, int)
        or isinstance(kernel_size, bool)
        or kernel_size <= 0
        or kernel_size % 2 == 0
    ):
        raise ValueError("Kernel size must be a positive odd integer")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gradient_x = cv2.Sobel(
        gray, cv2.CV_64F, 1, 0, ksize=kernel_size
    )
    gradient_y = cv2.Sobel(
        gray, cv2.CV_64F, 0, 1, ksize=kernel_size
    )

    return gradient_x, gradient_y


def calculate_scharr_gradient(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate horizontal and vertical Scharr gradients."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gradient_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
    gradient_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)

    return gradient_x, gradient_y


def calculate_laplacian(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """Calculate the Laplacian of a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if (
        not isinstance(kernel_size, int)
        or isinstance(kernel_size, bool)
        or kernel_size <= 0
        or kernel_size % 2 == 0
    ):
        raise ValueError("Kernel size must be a positive odd integer")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return cv2.Laplacian(gray, cv2.CV_64F, ksize=kernel_size)


def build_gaussian_pyramid(
    image: np.ndarray,
    levels: int = 3,
) -> list[np.ndarray]:
    """Build a Gaussian pyramid containing the original image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")
    if not isinstance(levels, int) or isinstance(levels, bool) or levels <= 0:
        raise ValueError("Levels must be a positive integer")

    pyramid = [image.copy()]
    for _ in range(levels):
        pyramid.append(cv2.pyrDown(pyramid[-1]))

    return pyramid


def build_laplacian_pyramid(
    image: np.ndarray,
    levels: int = 3,
) -> list[np.ndarray]:
    """Build a Laplacian pyramid with the coarsest Gaussian level."""
    gaussian = build_gaussian_pyramid(image, levels)
    pyramid = []

    for index in range(levels):
        height, width = gaussian[index].shape[:2]
        expanded = cv2.pyrUp(
            gaussian[index + 1],
            dstsize=(width, height),
        )
        pyramid.append(
            cv2.subtract(
                gaussian[index].astype(np.float32),
                expanded.astype(np.float32),
            )
        )

    pyramid.append(gaussian[-1])
    return pyramid


def match_template(
    image: np.ndarray,
    template: np.ndarray,
    method: int = cv2.TM_CCOEFF_NORMED,
) -> tuple[tuple[int, int], float]:
    """Find a template in an image and return its location and confidence."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")
    if template is None or template.size == 0:
        raise ValueError("Template must not be empty")
    if image.ndim not in (2, 3) or template.ndim not in (2, 3):
        raise ValueError("Images must be grayscale or color")
    if image.ndim != template.ndim:
        raise ValueError("Image and template must have matching dimensions")
    if image.ndim == 3 and image.shape[2] != template.shape[2]:
        raise ValueError("Image and template must have matching channels")
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        raise ValueError("Template must not be larger than image")

    methods = {
        cv2.TM_SQDIFF,
        cv2.TM_SQDIFF_NORMED,
        cv2.TM_CCORR,
        cv2.TM_CCORR_NORMED,
        cv2.TM_CCOEFF,
        cv2.TM_CCOEFF_NORMED,
    }
    if method not in methods:
        raise ValueError("Unsupported template matching method")

    result = cv2.matchTemplate(image, template, method)
    min_value, max_value, min_location, max_location = cv2.minMaxLoc(result)

    if method in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
        return min_location, float(min_value)

    return max_location, float(max_value)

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
def opening_image(
    image: np.ndarray,
    kernel_size: int = 5,
    iterations: int = 1,
) -> np.ndarray:
    """Apply morphological opening to a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if not isinstance(kernel_size, int) or kernel_size <= 0:
        raise ValueError("Kernel size must be a positive integer")

    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer")

    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)

    return cv2.morphologyEx(
        image,
        cv2.MORPH_OPEN,
        kernel,
        iterations=iterations,
    )


def load_image(path: str) -> np.ndarray:
    """Load an image from disk."""
    image = cv2.imread(path)

    if image is None:
        raise FileNotFoundError(f"Unable to load image: {path}")

    return image

def load_real_world_dataset(
    root: str | Path,
    category: str | None = None,
) -> list[dict[str, object]]:
    """Load real-world images with their category and file path."""
    root_path = Path(root)

    if not root_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root_path}")

    if category is not None:
        category_path = root_path / category

        if not category_path.is_dir():
            raise ValueError(f"Unknown dataset category: {category}")

        categories = [category_path]
    else:
        categories = sorted(
            path for path in root_path.iterdir() if path.is_dir()
        )

    dataset = []

    for category_path in categories:
        for image_path in sorted(category_path.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            image = load_image(str(image_path))

            dataset.append(
                {
                    "category": category_path.name,
                    "path": image_path,
                    "image": image,
                }
            )

    return dataset

def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an image to the given dimensions."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")

    return cv2.resize(image, (width, height))


def translate_image(
    image: np.ndarray,
    x: int,
    y: int,
) -> np.ndarray:
    """Translate an image horizontally and vertically."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if not isinstance(x, int) or isinstance(x, bool):
        raise ValueError("Translation values must be integers")

    if not isinstance(y, int) or isinstance(y, bool):
        raise ValueError("Translation values must be integers")

    height, width = image.shape[:2]
    matrix = np.float32([[1, 0, x], [0, 1, y]])

    return cv2.warpAffine(image, matrix, (width, height))


def rotate_image(
    image: np.ndarray,
    angle: float,
    scale: float = 1.0,
) -> np.ndarray:
    """Rotate an image around its center."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if not isinstance(angle, (int, float)) or isinstance(angle, bool):
        raise ValueError("Angle must be numeric")

    if not isinstance(scale, (int, float)) or isinstance(scale, bool):
        raise ValueError("Scale must be numeric")

    if scale <= 0:
        raise ValueError("Scale must be positive")

    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)

    return cv2.warpAffine(image, matrix, (width, height))


def affine_transform(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> np.ndarray:
    """Apply an affine transformation using three point pairs."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    try:
        src = np.asarray(src_points, dtype=np.float32)
        dst = np.asarray(dst_points, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("Affine points must be numeric") from None

    if src.shape != (3, 2) or dst.shape != (3, 2):
        raise ValueError("Affine transformations require three 2D points")

    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(dst)):
        raise ValueError("Affine points must be finite")

    matrix = cv2.getAffineTransform(src, dst)
    height, width = image.shape[:2]

    return cv2.warpAffine(image, matrix, (width, height))


def perspective_transform(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> np.ndarray:
    """Apply a perspective transformation using four point pairs."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    try:
        src = np.asarray(src_points, dtype=np.float32)
        dst = np.asarray(dst_points, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("Perspective points must be numeric") from None

    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("Perspective transformations require four 2D points")

    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(dst)):
        raise ValueError("Perspective points must be finite")

    matrix = cv2.getPerspectiveTransform(src, dst)
    height, width = image.shape[:2]

    return cv2.warpPerspective(image, matrix, (width, height))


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

def gaussian_blur(
    image: np.ndarray,
    kernel_size: tuple[int, int] = (5, 5),
) -> np.ndarray:
    """Apply Gaussian blur to a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if (
        not isinstance(kernel_size, tuple)
        or len(kernel_size) != 2
        or any(
            not isinstance(size, int) or size <= 0 or size % 2 == 0
            for size in kernel_size
        )
    ):
        raise ValueError("Kernel dimensions must be positive odd integers")

    return cv2.GaussianBlur(image, kernel_size, 0)


def median_blur(
    image: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    """Apply median blur to a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if not isinstance(kernel_size, int) or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer")

    return cv2.medianBlur(image, kernel_size)


def bilateral_filter(
    image: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 75,
    sigma_space: float = 75,
) -> np.ndarray:
    """Apply bilateral filtering to a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if not isinstance(diameter, int) or diameter <= 0:
        raise ValueError("Diameter must be a positive integer")

    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("Sigma values must be positive")

    return cv2.bilateralFilter(
        image,
        diameter,
        sigma_color,
        sigma_space,
    )


def non_local_means_denoising(
    image: np.ndarray,
    h: float = 10,
    h_color: float = 10,
    template_window_size: int = 7,
    search_window_size: int = 21,
) -> np.ndarray:
    """Apply non-local means denoising to a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if h < 0 or h_color < 0:
        raise ValueError("Denoising strengths must be non-negative")

    if (
        not isinstance(template_window_size, int)
        or template_window_size <= 0
        or template_window_size % 2 == 0
    ):
        raise ValueError("Template window size must be a positive odd integer")

    if (
        not isinstance(search_window_size, int)
        or search_window_size <= 0
        or search_window_size % 2 == 0
    ):
        raise ValueError("Search window size must be a positive odd integer")

    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h,
        h_color,
        template_window_size,
        search_window_size,
    )
def erode_image(
    image: np.ndarray,
    kernel_size: int = 5,
    iterations: int = 1,
) -> np.ndarray:
    """Apply morphological erosion to a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if (
        not isinstance(kernel_size, int)
        or kernel_size <= 0
    ):
        raise ValueError("Kernel size must be a positive integer")

    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer")

    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)

    return cv2.erode(image, kernel, iterations=iterations)
def dilate_image(
    image: np.ndarray,
    kernel_size: int = 5,
    iterations: int = 1,
) -> np.ndarray:
    """Apply morphological dilation to a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if not isinstance(kernel_size, int) or kernel_size <= 0:
        raise ValueError("Kernel size must be a positive integer")

    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer")

    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)

    return cv2.dilate(image, kernel, iterations=iterations)
def closing_image(
    image: np.ndarray,
    kernel_size: int = 5,
    iterations: int = 1,
) -> np.ndarray:
    """Apply morphological closing to a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if not isinstance(kernel_size, int) or kernel_size <= 0:
        raise ValueError("Kernel size must be a positive integer")

    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer")

    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)

    return cv2.morphologyEx(
        image,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=iterations,
    )
def find_contours(
    image: np.ndarray,
    mode: int = cv2.RETR_EXTERNAL,
    method: int = cv2.CHAIN_APPROX_SIMPLE,
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Find contours in a single-channel image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 2:
        raise ValueError("Image must be single-channel")

    contours, hierarchy = cv2.findContours(
        image.copy(),
        mode,
        method,
    )

    return contours, hierarchy
def draw_contours(
    image: np.ndarray,
    contours: list[np.ndarray],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Draw contours on a copy of a BGR image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if not isinstance(thickness, int) or thickness <= 0:
        raise ValueError("Thickness must be a positive integer")

    result = image.copy()
    cv2.drawContours(result, contours, -1, color, thickness)

    return result
def contour_area(contour: np.ndarray) -> float:
    """Calculate the area of a contour."""
    if contour is None or contour.size == 0:
        raise ValueError("Contour must not be empty")

    return float(cv2.contourArea(contour))
def contour_perimeter(contour: np.ndarray) -> float:
    """Calculate the perimeter of a contour."""
    if contour is None or contour.size == 0:
        raise ValueError("Contour must not be empty")

    return float(cv2.arcLength(contour, True))
def approximate_contour(
    contour: np.ndarray,
    epsilon: float = 0.02,
) -> np.ndarray:
    """Approximate a contour using the Douglas-Peucker algorithm."""
    if contour is None or contour.size == 0:
        raise ValueError("Contour must not be empty")

    if not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise ValueError("Epsilon must be a positive number")

    perimeter = cv2.arcLength(contour, True)
    return cv2.approxPolyDP(contour, epsilon * perimeter, True)
def convex_hull(contour: np.ndarray) -> np.ndarray:
    """Calculate the convex hull of a contour."""
    if contour is None or contour.size == 0:
        raise ValueError("Contour must not be empty")

    return cv2.convexHull(contour)
def binary_threshold(
    image: np.ndarray,
    threshold: int = 127,
    max_value: int = 255,
) -> np.ndarray:
    """Apply binary thresholding to a grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 2:
        raise ValueError("Image must be single-channel")

    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255")

    if not isinstance(max_value, (int, float)) or not 0 <= max_value <= 255:
        raise ValueError("Max value must be between 0 and 255")

    _, result = cv2.threshold(
        image,
        threshold,
        max_value,
        cv2.THRESH_BINARY,
    )
    return result
def adaptive_threshold(
    image: np.ndarray,
    max_value: int = 255,
    adaptive_method: int = cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    threshold_type: int = cv2.THRESH_BINARY,
    block_size: int = 11,
    c: float = 2,
) -> np.ndarray:
    """Apply adaptive thresholding to a grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 2:
        raise ValueError("Image must be single-channel")

    if not isinstance(max_value, (int, float)) or not 0 <= max_value <= 255:
        raise ValueError("Max value must be between 0 and 255")

    if adaptive_method not in (
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    ):
        raise ValueError("Unsupported adaptive method")

    if threshold_type not in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        raise ValueError("Unsupported threshold type")

    if not isinstance(block_size, int) or block_size < 3 or block_size % 2 == 0:
        raise ValueError("Block size must be an odd integer greater than or equal to 3")

    if not isinstance(c, (int, float)):
        raise ValueError("C must be a number")

    result = cv2.adaptiveThreshold(
        image,
        max_value,
        adaptive_method,
        threshold_type,
        block_size,
        c,
    )
    return result


def otsu_threshold(
    image: np.ndarray,
    max_value: int = 255,
    threshold_type: int = cv2.THRESH_BINARY,
) -> tuple[float, np.ndarray]:
    """Apply Otsu's automatic thresholding to a grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 2:
        raise ValueError("Image must be single-channel")

    if not isinstance(max_value, (int, float)) or not 0 <= max_value <= 255:
        raise ValueError("Max value must be between 0 and 255")

    if threshold_type not in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        raise ValueError("Unsupported threshold type")

    threshold, result = cv2.threshold(
        image,
        0,
        max_value,
        threshold_type | cv2.THRESH_OTSU,
    )
    return threshold, result



def calculate_grayscale_histogram(image: np.ndarray) -> np.ndarray:
    """Calculate a 256-bin histogram for a grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 2:
        raise ValueError("Image must be single-channel")

    histogram = cv2.calcHist([image], [0], None, [256], [0, 256])
    return histogram.flatten()


def calculate_color_histograms(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate separate histograms for B, G, and R channels."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have three color channels")

    histograms = tuple(
        cv2.calcHist([image], [channel], None, [256], [0, 256]).flatten()
        for channel in range(3)
    )
    return histograms


def equalize_histogram(image: np.ndarray) -> np.ndarray:
    """Apply histogram equalization to a grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 2:
        raise ValueError("Image must be single-channel")

    result = cv2.equalizeHist(image)
    return result
def detect_lines(
    image: np.ndarray,
    rho: float = 1,
    theta: float = np.pi / 180,
    threshold: int = 50,
    min_line_length: float = 50,
    max_line_gap: float = 10,
) -> np.ndarray | None:
    """Detect line segments using the probabilistic Hough transform."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if rho <= 0 or theta <= 0:
        raise ValueError("Rho and theta must be positive")

    if not isinstance(threshold, int) or threshold <= 0:
        raise ValueError("Threshold must be a positive integer")

    if min_line_length < 0 or max_line_gap < 0:
        raise ValueError("Line length and gap must be non-negative")

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(grayscale, 50, 150)

    return cv2.HoughLinesP(
        edges,
        rho,
        theta,
        threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )


def detect_circles(
    image: np.ndarray,
    dp: float = 1.2,
    min_distance: float = 50,
    param1: float = 100,
    param2: float = 30,
    min_radius: int = 0,
    max_radius: int = 0,
) -> np.ndarray | None:
    """Detect circles using the Hough circle transform."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if dp <= 0 or min_distance <= 0:
        raise ValueError("DP and minimum distance must be positive")

    if param1 <= 0 or param2 <= 0:
        raise ValueError("Detection parameters must be positive")

    if (
        not isinstance(min_radius, int)
        or not isinstance(max_radius, int)
        or min_radius < 0
        or max_radius < 0
    ):
        raise ValueError("Radius values must be non-negative integers")

    if max_radius > 0 and max_radius < min_radius:
        raise ValueError("Maximum radius must not be less than minimum radius")

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grayscale, (9, 9), 2)

    return cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp,
        min_distance,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )


def convert_to_hsv(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to HSV color space."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def convert_to_lab(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to LAB color space."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)


def segment_color_hsv(
    image: np.ndarray,
    lower: tuple[int, int, int],
    upper: tuple[int, int, int],
) -> np.ndarray:
    """Create a binary mask for a color range in HSV space."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if (
        not isinstance(lower, tuple)
        or not isinstance(upper, tuple)
        or len(lower) != 3
        or len(upper) != 3
    ):
        raise ValueError("HSV bounds must be tuples of three integers")

    if any(
        not isinstance(value, int) or isinstance(value, bool)
        for value in lower + upper
    ):
        raise ValueError("HSV bounds must contain integers")

    if any(
        low < 0 or high > limit or low > high or high < 0 or low > limit
        for low, high, limit in zip(lower, upper, (179, 255, 255))
    ):
        raise ValueError("Invalid HSV range")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, lower, upper)