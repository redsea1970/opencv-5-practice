
import cv2
import numpy as np


def _validate_frame(frame: np.ndarray, name: str) -> np.ndarray:
    """Validate a color frame and convert it to grayscale."""
    if frame is None or frame.size == 0:
        raise ValueError(f"{name} must not be empty")

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"{name} must have 3 color channels")

    if frame.dtype != np.uint8:
        raise ValueError(f"{name} must have uint8 dtype")

    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def detect_tracking_points(
    image: np.ndarray,
    max_corners: int = 100,
    quality_level: float = 0.01,
    min_distance: float = 7.0,
) -> np.ndarray | None:
    """Detect Shi-Tomasi corners for optical flow tracking."""
    grayscale = _validate_frame(image, "Image")

    if (
        not isinstance(max_corners, int)
        or isinstance(max_corners, bool)
        or max_corners <= 0
    ):
        raise ValueError("Maximum corners must be a positive integer")

    if (
        not isinstance(quality_level, (int, float))
        or isinstance(quality_level, bool)
        or not np.isfinite(quality_level)
        or not 0 < quality_level <= 1
    ):
        raise ValueError("Quality level must be between 0 and 1")

    if (
        not isinstance(min_distance, (int, float))
        or isinstance(min_distance, bool)
        or not np.isfinite(min_distance)
        or min_distance < 0
    ):
        raise ValueError("Minimum distance must be a non-negative number")

    return cv2.goodFeaturesToTrack(
        grayscale,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
    )


def track_points_lk(
    previous_frame: np.ndarray,
    next_frame: np.ndarray,
    points: np.ndarray,
    window_size: tuple[int, int] = (21, 21),
    max_level: int = 3,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Track feature points between two frames using Lucas-Kanade optical flow."""
    previous_gray = _validate_frame(previous_frame, "Previous frame")
    next_gray = _validate_frame(next_frame, "Next frame")

    if previous_frame.shape != next_frame.shape:
        raise ValueError("Frames must have the same shape")

    if not isinstance(points, np.ndarray):
        raise ValueError("Points must be a NumPy array")

    if points.size == 0:
        raise ValueError("Points must not be empty")

    if points.ndim == 2 and points.shape[1] == 2:
        points = points.reshape(-1, 1, 2)
    elif points.ndim != 3 or points.shape[1:] != (1, 2):
        raise ValueError("Points must have shape (N, 2) or (N, 1, 2)")

    if not np.issubdtype(points.dtype, np.number):
        raise ValueError("Points must contain numeric values")

    if not np.isfinite(points).all():
        raise ValueError("Points must contain finite values")

    if (
        not isinstance(window_size, tuple)
        or len(window_size) != 2
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in window_size
        )
    ):
        raise ValueError("Window size must contain two positive integers")

    if (
        not isinstance(max_level, int)
        or isinstance(max_level, bool)
        or max_level < 0
    ):
        raise ValueError("Maximum pyramid level must be a non-negative integer")

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        10,
        0.03,
    )

    return cv2.calcOpticalFlowPyrLK(
        previous_gray,
        next_gray,
        points.astype(np.float32),
        None,
        winSize=window_size,
        maxLevel=max_level,
        criteria=criteria,
    )
