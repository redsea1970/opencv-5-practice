"""Tests for monocular SLAM camera tracking."""

import cv2
import numpy as np
import pytest

from opencv_practice.slam_utils import KeyFrame, MapPoint, SLAMMap
from opencv_practice.slam_tracking import (
    _has_spatially_distributed_inliers,
    track_frame,
)


@pytest.fixture
def camera_matrix():
    return np.array(
        [
            [500.0, 0.0, 320.0],
            [0.0, 500.0, 240.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


@pytest.fixture
def synthetic_map():
    rng = np.random.default_rng(42)
    points_3d = rng.uniform(
        [-1.5, -1.0, 4.0],
        [1.5, 1.0, 8.0],
        size=(30, 3),
    )
    descriptors = rng.integers(
        0, 256, size=(30, 32), dtype=np.uint8
    )

    slam_map = SLAMMap()
    keyframe = KeyFrame(
        id=0,
        timestamp=0.0,
        pose=np.eye(4),
        keypoints=np.zeros((30, 2)),
        descriptors=descriptors.copy(),
    )
    slam_map.add_keyframe(keyframe)

    for index, (point, descriptor) in enumerate(
        zip(points_3d, descriptors)
    ):
        slam_map.add_map_point(
            MapPoint(
                id=index,
                position=point,
                descriptor=descriptor.copy(),
            )
        )
        slam_map.add_observation(0, index, index)

    return slam_map, points_3d, descriptors


@pytest.fixture
def synthetic_frame(camera_matrix, synthetic_map):
    _, points_3d, descriptors = synthetic_map

    rotation_vector = np.array([0.01, -0.02, 0.005])
    translation = np.array([0.2, 0.0, 0.0])

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    points_camera = (
        rotation_matrix @ points_3d.T + translation.reshape(3, 1)
    ).T

    projected = (camera_matrix @ points_camera.T).T
    keypoints_2d = projected[:, :2] / projected[:, 2:3]

    keypoints = [
        cv2.KeyPoint(float(point[0]), float(point[1]), 31)
        for point in keypoints_2d
    ]

    return keypoints, descriptors.copy(), rotation_matrix, translation


def test_track_frame_success(
    camera_matrix,
    synthetic_map,
    synthetic_frame,
    monkeypatch,
):
    slam_map, _, _ = synthetic_map
    keypoints, descriptors, expected_rotation, expected_translation = (
        synthetic_frame
    )

    monkeypatch.setattr(
        "opencv_practice.slam_tracking.detect_orb_features",
        lambda image, n_features: (keypoints, descriptors),
    )

    result = track_frame(
        np.zeros((480, 640, 3), dtype=np.uint8),
        slam_map,
        camera_matrix,
    )

    assert result.success
    assert result.num_matches == 30
    assert result.num_inliers >= 20
    assert result.pose.shape == (4, 4)

    expected_pose = np.eye(4)
    expected_pose[:3, :3] = expected_rotation.T
    expected_pose[:3, 3] = (
        -expected_rotation.T @ expected_translation
    )
    assert np.allclose(result.pose, expected_pose, atol=1e-4)


def test_track_frame_invalid_image(camera_matrix, synthetic_map):
    slam_map, _, _ = synthetic_map

    with pytest.raises(ValueError, match="Image"):
        track_frame(None, slam_map, camera_matrix)


def test_track_frame_invalid_map(camera_matrix):
    with pytest.raises(ValueError, match="SLAMMap"):
        track_frame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            None,
            camera_matrix,
        )


def test_track_frame_invalid_camera_matrix(synthetic_map):
    slam_map, _, _ = synthetic_map

    with pytest.raises(ValueError, match="Camera matrix"):
        track_frame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            slam_map,
            np.eye(4),
        )


def test_track_frame_too_few_map_points(camera_matrix, monkeypatch):
    slam_map = SLAMMap()

    monkeypatch.setattr(
        "opencv_practice.slam_tracking.detect_orb_features",
        lambda image, n_features: (
            [cv2.KeyPoint(100.0, 100.0, 31)],
            np.zeros((1, 32), dtype=np.uint8),
        ),
    )

    result = track_frame(
        np.zeros((480, 640, 3), dtype=np.uint8),
        slam_map,
        camera_matrix,
    )

    assert not result.success
    assert result.pose is None
    assert result.num_matches == 0
    assert result.num_inliers == 0


def test_track_frame_no_features(
    camera_matrix,
    synthetic_map,
    monkeypatch,
):
    slam_map, _, _ = synthetic_map

    monkeypatch.setattr(
        "opencv_practice.slam_tracking.detect_orb_features",
        lambda image, n_features: ([], None),
    )

    result = track_frame(
        np.zeros((480, 640, 3), dtype=np.uint8),
        slam_map,
        camera_matrix,
    )

    assert not result.success
    assert result.pose is None
    assert result.num_matches == 0


def test_track_frame_pnp_failure(
    camera_matrix,
    synthetic_map,
    synthetic_frame,
    monkeypatch,
):
    slam_map, _, _ = synthetic_map
    keypoints, descriptors, _, _ = synthetic_frame

    monkeypatch.setattr(
        "opencv_practice.slam_tracking.detect_orb_features",
        lambda image, n_features: (keypoints, descriptors),
    )
    monkeypatch.setattr(
        cv2,
        "solvePnPRansac",
        lambda *args, **kwargs: (False, None, None, None),
    )

    result = track_frame(
        np.zeros((480, 640, 3), dtype=np.uint8),
        slam_map,
        camera_matrix,
    )

    assert not result.success
    assert result.pose is None


@pytest.mark.parametrize("value", [0, True, 1.5])
def test_track_frame_invalid_n_features(
    camera_matrix, synthetic_map, value
):
    slam_map, _, _ = synthetic_map
    with pytest.raises(ValueError, match="n_features"):
        track_frame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            slam_map, camera_matrix, n_features=value,
        )


@pytest.mark.parametrize("value", [3, True, 4.5])
def test_track_frame_invalid_min_inliers(
    camera_matrix, synthetic_map, value
):
    slam_map, _, _ = synthetic_map
    with pytest.raises(ValueError, match="min_inliers"):
        track_frame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            slam_map, camera_matrix, min_inliers=value,
        )


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_track_frame_invalid_max_distance(
    camera_matrix, synthetic_map, value
):
    slam_map, _, _ = synthetic_map
    with pytest.raises(ValueError, match="max_distance"):
        track_frame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            slam_map, camera_matrix, max_distance=value,
        )


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_track_frame_invalid_reprojection_error(
    camera_matrix, synthetic_map, value
):
    slam_map, _, _ = synthetic_map
    with pytest.raises(ValueError, match="reprojection_error"):
        track_frame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            slam_map, camera_matrix, reprojection_error=value,
        )


@pytest.mark.parametrize("value", [0, 1, -0.1, 1.1])
def test_track_frame_invalid_confidence(
    camera_matrix, synthetic_map, value
):
    slam_map, _, _ = synthetic_map
    with pytest.raises(ValueError, match="confidence"):
        track_frame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            slam_map, camera_matrix, confidence=value,
        )


@pytest.mark.parametrize("value", [0, True, 1.5])
def test_track_frame_invalid_iterations_count(
    camera_matrix, synthetic_map, value
):
    slam_map, _, _ = synthetic_map
    with pytest.raises(ValueError, match="iterations_count"):
        track_frame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            slam_map, camera_matrix, iterations_count=value,
        )


def test_track_frame_too_few_matches(
    camera_matrix, synthetic_map, synthetic_frame, monkeypatch
):
    slam_map, _, _ = synthetic_map
    keypoints, descriptors, _, _ = synthetic_frame

    monkeypatch.setattr(
        "opencv_practice.slam_tracking.detect_orb_features",
        lambda image, n_features: (keypoints, descriptors),
    )
    monkeypatch.setattr(
        "opencv_practice.slam_tracking.match_orb_features",
        lambda *args, **kwargs: [
            cv2.DMatch(0, 0, 0.0),
            cv2.DMatch(1, 1, 0.0),
            cv2.DMatch(2, 2, 0.0),
        ],
    )

    result = track_frame(
        np.zeros((480, 640, 3), dtype=np.uint8),
        slam_map, camera_matrix,
    )

    assert not result.success
    assert result.pose is None
    assert result.num_matches == 3
    assert result.num_inliers == 0


def test_track_frame_invalid_match_indices(
    camera_matrix, synthetic_map, synthetic_frame, monkeypatch
):
    slam_map, _, _ = synthetic_map
    keypoints, descriptors, _, _ = synthetic_frame

    monkeypatch.setattr(
        "opencv_practice.slam_tracking.detect_orb_features",
        lambda image, n_features: (keypoints, descriptors),
    )
    monkeypatch.setattr(
        "opencv_practice.slam_tracking.match_orb_features",
        lambda *args, **kwargs: [
            cv2.DMatch(100, 0, 0.0),
            cv2.DMatch(101, 1, 0.0),
            cv2.DMatch(102, 2, 0.0),
            cv2.DMatch(103, 3, 0.0),
        ],
    )

    result = track_frame(
        np.zeros((480, 640, 3), dtype=np.uint8),
        slam_map, camera_matrix,
    )

    assert not result.success
    assert result.pose is None
    assert result.num_matches == 0
    assert result.num_inliers == 0

def test_track_frame_rejects_low_inlier_ratio(
    camera_matrix,
    synthetic_map,
    synthetic_frame,
    monkeypatch,
):
    slam_map, _, _ = synthetic_map
    keypoints, descriptors, _, _ = synthetic_frame

    monkeypatch.setattr(
        "opencv_practice.slam_tracking.detect_orb_features",
        lambda image, n_features: (keypoints, descriptors),
    )
    monkeypatch.setattr(
        cv2,
        "solvePnPRansac",
        lambda *args, **kwargs: (
            True,
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            np.arange(6).reshape(-1, 1),
        ),
    )

    result = track_frame(
        np.zeros((480, 640, 3), dtype=np.uint8),
        slam_map,
        camera_matrix,
    )

    assert not result.success
    assert result.pose is None
    assert result.num_matches == 30
    assert result.num_inliers == 6


def test_track_frame_rejects_spatially_collapsed_inliers(
    camera_matrix,
    synthetic_map,
    monkeypatch,
):
    slam_map, _, descriptors = synthetic_map

    keypoints = [
        cv2.KeyPoint(
            float(350 + index % 5),
            float(400 + index % 4),
            31,
        )
        for index in range(30)
    ]

    monkeypatch.setattr(
        "opencv_practice.slam_tracking.detect_orb_features",
        lambda image, n_features: (keypoints, descriptors),
    )
    monkeypatch.setattr(
        cv2,
        "solvePnPRansac",
        lambda *args, **kwargs: (
            True,
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            np.arange(20).reshape(-1, 1),
        ),
    )

    result = track_frame(
        np.zeros((480, 640, 3), dtype=np.uint8),
        slam_map,
        camera_matrix,
    )

    assert not result.success
    assert result.pose is None
    assert result.num_matches == 30
    assert result.num_inliers == 20


def test_spatial_inliers_reject_invalid_image_shape():
    points = np.array([[10.0, 10.0]] * 4)
    indices = np.arange(4)

    assert not _has_spatially_distributed_inliers(
        points, indices, (0, 640, 3)
    )


def test_spatial_inliers_reject_too_few_points():
    points = np.array(
        [[10.0, 10.0], [100.0, 100.0], [200.0, 200.0]]
    )
    indices = np.arange(3)

    assert not _has_spatially_distributed_inliers(
        points, indices, (480, 640, 3)
    )


def test_track_frame_rejects_invalid_pnp_inlier_indices(
    camera_matrix,
    synthetic_map,
    synthetic_frame,
    monkeypatch,
):
    slam_map, _, _ = synthetic_map
    keypoints, descriptors, _, _ = synthetic_frame

    monkeypatch.setattr(
        "opencv_practice.slam_tracking.detect_orb_features",
        lambda image, n_features: (keypoints, descriptors),
    )
    monkeypatch.setattr(
        cv2,
        "solvePnPRansac",
        lambda *args, **kwargs: (
            True,
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            np.array([[0], [1], [2], [3], [4], [100]]),
        ),
    )

    result = track_frame(
        np.zeros((480, 640, 3), dtype=np.uint8),
        slam_map,
        camera_matrix,
    )

    assert not result.success
    assert result.pose is None
    assert result.num_inliers == 6
