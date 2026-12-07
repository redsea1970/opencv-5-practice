
"""Tests for monocular visual odometry utilities."""

import cv2
import numpy as np
import pytest

from opencv_practice.visual_odometry import (
    _validate_camera_matrix,
    _validate_points,
    estimate_essential_matrix,
    recover_camera_pose,
)


@pytest.fixture
def camera_matrix():
    return np.array(
        [
            [500.0, 0.0, 320.0],
            [0.0, 500.0, 240.0],
            [0.0, 0.0, 1.0],
        ]
    )


@pytest.fixture
def corresponding_points():
    points1 = np.array(
        [[100, 100], [200, 100], [300, 100], [100, 200], [200, 200]],
        dtype=np.float64,
    )
    points2 = points1 + np.array([10.0, 0.0])
    return points1, points2


def test_validate_points(corresponding_points):
    points1, points2 = _validate_points(*corresponding_points)

    assert points1.dtype == np.float64
    assert points2.dtype == np.float64
    assert points1.shape == (5, 2)


@pytest.mark.parametrize(
    "points",
    [
        None,
        [[1, 2], [3, 4]],
    ],
)
def test_validate_points_invalid_type(points):
    valid = np.zeros((5, 2))

    with pytest.raises(ValueError, match="NumPy array"):
        _validate_points(points, valid)


@pytest.mark.parametrize(
    "points",
    [
        np.zeros(5),
        np.zeros((5, 3)),
    ],
)
def test_validate_points_invalid_shape(points):
    with pytest.raises(ValueError, match="shape"):
        _validate_points(points, np.zeros((5, 2)))


def test_validate_points_invalid_dtype():
    points = np.full((5, 2), "invalid")

    with pytest.raises(ValueError, match="numeric"):
        _validate_points(points, np.zeros((5, 2)))


def test_validate_points_non_finite():
    points = np.zeros((5, 2))
    points[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        _validate_points(points, np.zeros((5, 2)))


def test_validate_points_different_lengths():
    with pytest.raises(ValueError, match="same length"):
        _validate_points(np.zeros((5, 2)), np.zeros((4, 2)))


def test_validate_camera_matrix(camera_matrix):
    result = _validate_camera_matrix(camera_matrix)

    assert result.shape == (3, 3)
    assert result.dtype == np.float64


def test_validate_camera_matrix_invalid_type():
    with pytest.raises(ValueError, match="NumPy array"):
        _validate_camera_matrix([[500, 0, 320], [0, 500, 240], [0, 0, 1]])


def test_validate_camera_matrix_invalid_shape():
    with pytest.raises(ValueError, match="shape"):
        _validate_camera_matrix(np.eye(4))


def test_validate_camera_matrix_invalid_dtype():
    with pytest.raises(ValueError, match="numeric"):
        _validate_camera_matrix(np.full((3, 3), "invalid"))


def test_validate_camera_matrix_non_finite():
    matrix = np.eye(3)
    matrix[0, 0] = np.inf

    with pytest.raises(ValueError, match="finite"):
        _validate_camera_matrix(matrix)


@pytest.mark.parametrize(
    "focal_lengths",
    [
        (0.0, 500.0),
        (500.0, -1.0),
    ],
)
def test_validate_camera_matrix_invalid_focal_lengths(focal_lengths):
    matrix = np.eye(3)
    matrix[0, 0], matrix[1, 1] = focal_lengths

    with pytest.raises(ValueError, match="focal lengths"):
        _validate_camera_matrix(matrix)


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("ransac_threshold", 0),
        ("ransac_threshold", True),
        ("ransac_threshold", float("inf")),
        ("ransac_threshold", "invalid"),
        ("confidence", 0),
        ("confidence", 1),
        ("confidence", True),
        ("confidence", float("nan")),
        ("confidence", "invalid"),
        ("max_iterations", 0),
        ("max_iterations", -1),
        ("max_iterations", True),
        ("max_iterations", 1.5),
    ],
)
def test_estimate_essential_matrix_invalid_parameters(
    camera_matrix,
    corresponding_points,
    parameter,
    value,
):
    points1, points2 = corresponding_points

    with pytest.raises(ValueError):
        estimate_essential_matrix(
            points1,
            points2,
            camera_matrix,
            **{parameter: value},
        )


def test_estimate_essential_matrix_insufficient_points(camera_matrix):
    points = np.zeros((4, 2))

    essential, mask = estimate_essential_matrix(
        points,
        points,
        camera_matrix,
    )

    assert essential is None
    assert mask is None


def test_estimate_essential_matrix_success(
    monkeypatch,
    camera_matrix,
    corresponding_points,
):
    expected_matrix = np.eye(3)
    expected_mask = np.ones((5, 1), dtype=np.uint8)

    def fake_find_essential_matrix(points1, points2, matrix, **kwargs):
        assert points1.shape == (5, 2)
        assert points2.shape == (5, 2)
        assert np.array_equal(matrix, camera_matrix)
        assert kwargs["method"] == cv2.RANSAC
        assert kwargs["prob"] == 0.999
        assert kwargs["threshold"] == 1.0
        assert kwargs["maxIters"] == 1000
        return expected_matrix, expected_mask

    monkeypatch.setattr(cv2, "findEssentialMat", fake_find_essential_matrix)

    essential, mask = estimate_essential_matrix(
        *corresponding_points,
        camera_matrix,
    )

    assert np.array_equal(essential, expected_matrix)
    assert np.array_equal(mask, expected_mask)


@pytest.mark.parametrize(
    "essential_matrix",
    [
        None,
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    ],
)
def test_recover_camera_pose_invalid_matrix_type(essential_matrix):
    with pytest.raises(ValueError, match="NumPy array"):
        recover_camera_pose(
            essential_matrix,
            np.zeros((5, 2)),
            np.zeros((5, 2)),
            np.eye(3),
        )


def test_recover_camera_pose_invalid_matrix_shape():
    with pytest.raises(ValueError, match="shape"):
        recover_camera_pose(
            np.eye(4),
            np.zeros((5, 2)),
            np.zeros((5, 2)),
            np.eye(3),
        )


def test_recover_camera_pose_invalid_matrix_dtype():
    matrix = np.full((3, 3), "invalid")

    with pytest.raises(ValueError, match="numeric"):
        recover_camera_pose(
            matrix,
            np.zeros((5, 2)),
            np.zeros((5, 2)),
            np.eye(3),
        )


def test_recover_camera_pose_non_finite_matrix():
    matrix = np.eye(3)
    matrix[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        recover_camera_pose(
            matrix,
            np.zeros((5, 2)),
            np.zeros((5, 2)),
            np.eye(3),
        )


def test_recover_camera_pose_insufficient_points():
    points = np.zeros((4, 2))

    with pytest.raises(ValueError, match="At least five"):
        recover_camera_pose(
            np.eye(3),
            points,
            points,
            np.eye(3),
        )


@pytest.mark.parametrize(
    "mask",
    [
        "invalid",
        np.ones((4, 1), dtype=np.uint8),
        np.full((5, 1), "invalid"),
        np.array([[0], [0], [0], [0], [np.nan]]),
    ],
)
def test_recover_camera_pose_invalid_mask(
    mask,
    camera_matrix,
    corresponding_points,
):
    points1, points2 = corresponding_points

    with pytest.raises(ValueError):
        recover_camera_pose(
            np.eye(3),
            points1,
            points2,
            camera_matrix,
            inlier_mask=mask,
        )


@pytest.mark.parametrize(
    "mask",
    [
        None,
        np.ones(5, dtype=np.uint8),
        np.ones((5, 1), dtype=np.uint8),
    ],
)
def test_recover_camera_pose_success(
    monkeypatch,
    camera_matrix,
    corresponding_points,
    mask,
):
    points1, points2 = corresponding_points
    expected_rotation = np.eye(3)
    expected_translation = np.array([[1.0], [0.0], [0.0]])
    expected_mask = np.ones((5, 1), dtype=np.uint8)

    def fake_recover_pose(
        essential,
        first,
        second,
        matrix,
        mask=None,
    ):
        assert np.array_equal(essential, np.eye(3))
        assert first.shape == (5, 2)
        assert second.shape == (5, 2)
        assert np.array_equal(matrix, camera_matrix)

        if mask is not None:
            assert mask.shape == (5, 1)
            assert mask.dtype == np.uint8

        return 5, expected_rotation, expected_translation, expected_mask

    monkeypatch.setattr(cv2, "recoverPose", fake_recover_pose)

    result = recover_camera_pose(
        np.eye(3),
        points1,
        points2,
        camera_matrix,
        inlier_mask=mask,
    )

    count, rotation, translation, result_mask = result

    assert count == 5
    assert np.array_equal(rotation, expected_rotation)
    assert np.array_equal(translation, expected_translation)
    assert np.array_equal(result_mask, expected_mask)
