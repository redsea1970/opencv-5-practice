
import cv2
import numpy as np
import pytest

from opencv_practice.tracking_utils import (
    detect_tracking_points,
    track_points_lk,
)


@pytest.fixture
def sample_frame():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    for x in range(20, 140, 30):
        for y in range(20, 100, 30):
            cv2.rectangle(
                frame,
                (x, y),
                (x + 10, y + 10),
                (255, 255, 255),
                -1,
            )

    return frame


@pytest.fixture
def shifted_frame(sample_frame):
    matrix = np.float32([[1, 0, 5], [0, 1, 3]])
    return cv2.warpAffine(
        sample_frame,
        matrix,
        (160, 120),
    )


def test_detect_tracking_points(sample_frame):
    points = detect_tracking_points(sample_frame)

    assert points is not None
    assert points.ndim == 3
    assert points.shape[1:] == (1, 2)
    assert len(points) > 0
    assert points.dtype == np.float32


def test_detect_tracking_points_custom_parameters(sample_frame):
    points = detect_tracking_points(
        sample_frame,
        max_corners=10,
        quality_level=0.05,
        min_distance=10.0,
    )

    assert points is not None
    assert len(points) <= 10


def test_detect_tracking_points_without_corners():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    assert detect_tracking_points(image) is None


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.array([], dtype=np.uint8),
    ],
)
def test_detect_tracking_points_empty_image(image):
    with pytest.raises(ValueError, match="must not be empty"):
        detect_tracking_points(image)


def test_detect_tracking_points_invalid_dimensions():
    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError, match="3 color channels"):
        detect_tracking_points(image)


def test_detect_tracking_points_invalid_dtype():
    image = np.zeros((100, 100, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="uint8"):
        detect_tracking_points(image)


@pytest.mark.parametrize(
    "max_corners",
    [0, -1, 1.5, True],
)
def test_detect_tracking_points_invalid_max_corners(
    sample_frame,
    max_corners,
):
    with pytest.raises(ValueError, match="positive integer"):
        detect_tracking_points(
            sample_frame,
            max_corners=max_corners,
        )


@pytest.mark.parametrize(
    "quality_level",
    [0, -0.1, 1.1, float("nan"), float("inf"), True],
)
def test_detect_tracking_points_invalid_quality(
    sample_frame,
    quality_level,
):
    with pytest.raises(ValueError, match="Quality level"):
        detect_tracking_points(
            sample_frame,
            quality_level=quality_level,
        )


@pytest.mark.parametrize(
    "min_distance",
    [-1, float("nan"), float("inf"), True],
)
def test_detect_tracking_points_invalid_min_distance(
    sample_frame,
    min_distance,
):
    with pytest.raises(ValueError, match="Minimum distance"):
        detect_tracking_points(
            sample_frame,
            min_distance=min_distance,
        )


def test_track_points_lk(sample_frame, shifted_frame):
    points = np.array(
        [
            [[25.0, 25.0]],
            [[55.0, 55.0]],
            [[85.0, 85.0]],
        ],
        dtype=np.float32,
    )

    next_points, status, error = track_points_lk(
        sample_frame,
        shifted_frame,
        points,
    )

    assert next_points is not None
    assert status is not None
    assert error is not None

    assert next_points.shape == points.shape
    assert status.shape == (3, 1)
    assert np.all(status == 1)

    displacement = next_points - points
    assert np.allclose(displacement, [5, 3], atol=1.0)


def test_track_points_lk_accepts_flat_points(
    sample_frame,
    shifted_frame,
):
    points = np.array(
        [[25.0, 25.0], [55.0, 55.0]],
        dtype=np.float32,
    )

    next_points, status, error = track_points_lk(
        sample_frame,
        shifted_frame,
        points,
    )

    assert next_points is not None
    assert next_points.shape == (2, 1, 2)
    assert status is not None
    assert error is not None


@pytest.mark.parametrize(
    "frame",
    [
        None,
        np.array([], dtype=np.uint8),
    ],
)
def test_track_points_lk_empty_frame(frame, sample_frame):
    points = np.array([[[25.0, 25.0]]], dtype=np.float32)

    with pytest.raises(ValueError, match="must not be empty"):
        track_points_lk(frame, sample_frame, points)


def test_track_points_lk_invalid_frame_dimensions(sample_frame):
    invalid_frame = np.zeros((120, 160), dtype=np.uint8)
    points = np.array([[[25.0, 25.0]]], dtype=np.float32)

    with pytest.raises(ValueError, match="3 color channels"):
        track_points_lk(invalid_frame, sample_frame, points)


def test_track_points_lk_invalid_frame_dtype(sample_frame):
    invalid_frame = np.zeros((120, 160, 3), dtype=np.float32)
    points = np.array([[[25.0, 25.0]]], dtype=np.float32)

    with pytest.raises(ValueError, match="uint8"):
        track_points_lk(invalid_frame, sample_frame, points)


def test_track_points_lk_different_frame_shapes(sample_frame):
    next_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    points = np.array([[[25.0, 25.0]]], dtype=np.float32)

    with pytest.raises(ValueError, match="same shape"):
        track_points_lk(sample_frame, next_frame, points)


def test_track_points_lk_invalid_points_type(sample_frame):
    with pytest.raises(ValueError, match="NumPy array"):
        track_points_lk(
            sample_frame,
            sample_frame,
            [[25.0, 25.0]],
        )


def test_track_points_lk_empty_points(sample_frame):
    points = np.array([], dtype=np.float32)

    with pytest.raises(ValueError, match="must not be empty"):
        track_points_lk(sample_frame, sample_frame, points)


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((2, 3), dtype=np.float32),
        np.zeros((2, 2, 2), dtype=np.float32),
        np.zeros((2, 1, 3), dtype=np.float32),
    ],
)
def test_track_points_lk_invalid_points_shape(sample_frame, points):
    with pytest.raises(ValueError, match="shape"):
        track_points_lk(sample_frame, sample_frame, points)


def test_track_points_lk_non_numeric_points(sample_frame):
    points = np.array([[["invalid", "invalid"]]])

    with pytest.raises(ValueError, match="numeric"):
        track_points_lk(sample_frame, sample_frame, points)


@pytest.mark.parametrize(
    "points",
    [
        np.array([[[float("nan"), 10.0]]]),
        np.array([[[float("inf"), 10.0]]]),
    ],
)
def test_track_points_lk_non_finite_points(sample_frame, points):
    with pytest.raises(ValueError, match="finite"):
        track_points_lk(sample_frame, sample_frame, points)


@pytest.mark.parametrize(
    "window_size",
    [
        (0, 21),
        (21, -1),
        (21.5, 21),
        (21, True),
        [21, 21],
        (21,),
    ],
)
def test_track_points_lk_invalid_window_size(
    sample_frame,
    window_size,
):
    points = np.array([[[25.0, 25.0]]], dtype=np.float32)

    with pytest.raises(ValueError, match="Window size"):
        track_points_lk(
            sample_frame,
            sample_frame,
            points,
            window_size=window_size,
        )


@pytest.mark.parametrize(
    "max_level",
    [-1, 1.5, True],
)
def test_track_points_lk_invalid_max_level(
    sample_frame,
    max_level,
):
    points = np.array([[[25.0, 25.0]]], dtype=np.float32)

    with pytest.raises(ValueError, match="Maximum pyramid level"):
        track_points_lk(
            sample_frame,
            sample_frame,
            points,
            max_level=max_level,
        )
