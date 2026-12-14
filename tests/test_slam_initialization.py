
"""Tests for monocular SLAM initialization."""

import cv2
import numpy as np
import pytest

from opencv_practice.visual_odometry import CameraMotion
from opencv_practice.slam_initialization import initialize_slam_map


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
def synthetic_motion(camera_matrix):
    points_3d = np.array(
        [
            [-1.0, -0.5, 5.0],
            [0.5, -0.5, 6.0],
            [1.0, 0.5, 7.0],
            [-0.5, 1.0, 8.0],
            [0.8, 0.8, 9.0],
        ],
        dtype=np.float64,
    )

    rotation = np.eye(3)
    translation = np.array([[1.0], [0.0], [0.0]])

    points1_h = (camera_matrix @ points_3d.T).T
    points1 = points1_h[:, :2] / points1_h[:, 2:3]

    points_camera2 = (rotation @ points_3d.T + translation).T
    points2_h = (camera_matrix @ points_camera2.T).T
    points2 = points2_h[:, :2] / points2_h[:, 2:3]

    descriptors = np.arange(160, dtype=np.uint8).reshape(5, 32)

    return CameraMotion(
        rotation=rotation,
        translation=translation,
        essential_matrix=np.eye(3),
        num_matches=5,
        num_inliers=5,
        points1=points1,
        points2=points2,
        descriptors1=descriptors.copy(),
        descriptors2=descriptors.copy(),
    ), points_3d


def test_initialize_slam_map(camera_matrix, synthetic_motion):
    motion, expected_points = synthetic_motion

    result = initialize_slam_map(
        motion,
        camera_matrix,
        timestamp1=0.0,
        timestamp2=1.0,
    )

    assert len(result.keyframes) == 2
    assert len(result.map_points) == 5

    first = result.keyframes[0]
    second = result.keyframes[1]

    assert first.timestamp == 0.0
    assert second.timestamp == 1.0
    assert np.allclose(first.pose, np.eye(4))

    expected_second_pose = np.eye(4)
    expected_second_pose[:3, :3] = motion.rotation.T
    expected_second_pose[:3, 3] = (
        -motion.rotation.T @ motion.translation.reshape(3)
    )

    assert np.allclose(second.pose, expected_second_pose)

    for index, expected in enumerate(expected_points):
        map_point = result.map_points[index]

        assert np.allclose(map_point.position, expected, atol=1e-5)
        assert np.array_equal(
            map_point.descriptor,
            motion.descriptors1[index],
        )
        assert map_point.observations == {
            0: index,
            1: index,
        }

        assert first.map_point_ids[index] == index
        assert second.map_point_ids[index] == index


def test_invalid_motion_type(camera_matrix):
    with pytest.raises(ValueError, match="Motion"):
        initialize_slam_map(None, camera_matrix)


@pytest.mark.parametrize(
    ("timestamp1", "timestamp2"),
    [
        ("invalid", 1.0),
        (True, 1.0),
        (float("nan"), 1.0),
        (-1.0, 1.0),
        (0.0, float("inf")),
        (2.0, 1.0),
        (1.0, 1.0),
    ],
)
def test_invalid_timestamps(
    camera_matrix,
    synthetic_motion,
    timestamp1,
    timestamp2,
):
    motion, _ = synthetic_motion

    with pytest.raises(ValueError):
        initialize_slam_map(
            motion,
            camera_matrix,
            timestamp1,
            timestamp2,
        )


@pytest.mark.parametrize(
    "rotation",
    [
        np.zeros((2, 2)),
        np.full((3, 3), np.nan),
    ],
)
def test_invalid_rotation(camera_matrix, synthetic_motion, rotation):
    motion, _ = synthetic_motion
    motion.rotation = rotation

    with pytest.raises(ValueError, match="Rotation"):
        initialize_slam_map(motion, camera_matrix)


@pytest.mark.parametrize(
    "translation",
    [
        np.array([1.0, 2.0]),
        np.array([1.0, np.nan, 0.0]),
    ],
)
def test_invalid_translation(
    camera_matrix,
    synthetic_motion,
    translation,
):
    motion, _ = synthetic_motion
    motion.translation = translation

    with pytest.raises(ValueError, match="Translation"):
        initialize_slam_map(motion, camera_matrix)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("points1", np.zeros(5)),
        ("points1", np.zeros((5, 3))),
        ("points2", np.zeros((4, 2))),
        ("points1", np.full((5, 2), np.nan)),
        ("points2", np.full((5, 2), np.nan)),
    ],
)
def test_invalid_points(
    camera_matrix,
    synthetic_motion,
    field,
    value,
):
    motion, _ = synthetic_motion
    setattr(motion, field, value)

    with pytest.raises(ValueError, match="points"):
        initialize_slam_map(motion, camera_matrix)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("descriptors1", None),
        ("descriptors2", None),
        ("descriptors1", np.zeros((5, 32), dtype=np.float32)),
        ("descriptors2", np.zeros((5, 32), dtype=np.float32)),
        ("descriptors1", np.zeros((5, 32, 1), dtype=np.uint8)),
        ("descriptors2", np.zeros((5, 32, 1), dtype=np.uint8)),
        ("descriptors1", np.zeros((5, 16), dtype=np.uint8)),
        ("descriptors2", np.zeros((5, 16), dtype=np.uint8)),
        ("descriptors1", np.zeros((4, 32), dtype=np.uint8)),
        ("descriptors2", np.zeros((4, 32), dtype=np.uint8)),
    ],
)
def test_invalid_descriptors(
    camera_matrix,
    synthetic_motion,
    field,
    value,
):
    motion, _ = synthetic_motion
    setattr(motion, field, value)

    with pytest.raises(ValueError, match="descriptors"):
        initialize_slam_map(motion, camera_matrix)


def test_too_few_points(camera_matrix, synthetic_motion):
    motion, _ = synthetic_motion
    motion.points1 = motion.points1[:1]
    motion.points2 = motion.points2[:1]
    motion.descriptors1 = motion.descriptors1[:1]
    motion.descriptors2 = motion.descriptors2[:1]

    assert initialize_slam_map(motion, camera_matrix) is None


def test_no_valid_homogeneous_points(
    camera_matrix,
    synthetic_motion,
    monkeypatch,
):
    motion, _ = synthetic_motion

    def fake_triangulate(*args):
        return np.zeros((4, len(motion.points1)))

    monkeypatch.setattr(cv2, "triangulatePoints", fake_triangulate)

    assert initialize_slam_map(motion, camera_matrix) is None


def test_points_with_negative_depth(camera_matrix, synthetic_motion):
    motion, _ = synthetic_motion

    negative_points = np.array(
        [
            [-1.0, -0.5, -5.0],
            [0.5, -0.5, -6.0],
            [1.0, 0.5, -7.0],
            [-0.5, 1.0, -8.0],
            [0.8, 0.8, -9.0],
        ],
        dtype=np.float64,
    )

    points1_h = (camera_matrix @ negative_points.T).T
    motion.points1 = points1_h[:, :2] / points1_h[:, 2:3]

    points_camera2 = (
        motion.rotation @ negative_points.T + motion.translation
    ).T
    points2_h = (camera_matrix @ points_camera2.T).T
    motion.points2 = points2_h[:, :2] / points2_h[:, 2:3]

    assert initialize_slam_map(motion, camera_matrix) is None


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("min_map_points", 1),
        ("min_map_points", 0),
        ("min_map_points", True),
        ("min_triangulation_angle", -1.0),
        ("min_triangulation_angle", 180.0),
        ("min_triangulation_angle", float("nan")),
        ("max_reprojection_error", 0.0),
        ("max_reprojection_error", -1.0),
        ("max_reprojection_error", float("inf")),
    ],
)
def test_invalid_initialization_parameters(
    camera_matrix,
    synthetic_motion,
    parameter,
    value,
):
    motion, _ = synthetic_motion

    with pytest.raises(ValueError):
        initialize_slam_map(
            motion,
            camera_matrix,
            **{parameter: value},
        )


def test_min_map_points_rejects_insufficient_map(
    camera_matrix,
    synthetic_motion,
):
    motion, _ = synthetic_motion

    result = initialize_slam_map(
        motion,
        camera_matrix,
        min_map_points=6,
    )

    assert result is None


def test_min_triangulation_angle_rejects_low_parallax(
    camera_matrix,
    synthetic_motion,
):
    motion, _ = synthetic_motion

    result = initialize_slam_map(
        motion,
        camera_matrix,
        min_triangulation_angle=30.0,
    )

    assert result is None


def test_max_reprojection_error_rejects_inaccurate_points(
    camera_matrix,
    synthetic_motion,
):
    motion, _ = synthetic_motion
    motion.points2 = motion.points2.copy()
    motion.points2[0] += np.array([20.0, 20.0])

    result = initialize_slam_map(
        motion,
        camera_matrix,
        max_reprojection_error=1.0,
    )

    assert result is not None
    assert len(result.map_points) == 4
    assert 0 not in result.keyframes[0].map_point_ids
