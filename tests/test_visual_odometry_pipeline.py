
"""Tests for the visual odometry frame-motion pipeline."""

import cv2
import numpy as np
import pytest

import opencv_practice.visual_odometry as vo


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
def frames():
    first = np.zeros((100, 120, 3), dtype=np.uint8)
    second = np.ones((100, 120, 3), dtype=np.uint8)
    return first, second


@pytest.fixture
def successful_pipeline(monkeypatch):
    keypoints1 = [
        cv2.KeyPoint(float(i), float(i + 1), 1)
        for i in range(5)
    ]
    keypoints2 = [
        cv2.KeyPoint(float(i + 2), float(i + 3), 1)
        for i in range(5)
    ]
    descriptors = np.zeros((5, 32), dtype=np.uint8)
    matches = [
        cv2.DMatch(i, i, 10.0)
        for i in range(5)
    ]

    monkeypatch.setattr(
        vo,
        "detect_orb_features",
        lambda image, n_features: (
            keypoints1 if image[0, 0, 0] == 0 else keypoints2,
            descriptors,
        ),
    )
    monkeypatch.setattr(
        vo,
        "match_orb_features_knn",
        lambda first, second, ratio: matches,
    )

    essential = np.eye(3)
    mask = np.ones((5, 1), dtype=np.uint8)

    monkeypatch.setattr(
        vo,
        "estimate_essential_matrix",
        lambda *args, **kwargs: (essential, mask),
    )

    rotation = np.eye(3)
    translation = np.array([[1.0], [0.0], [0.0]])

    monkeypatch.setattr(
        vo,
        "recover_camera_pose",
        lambda *args, **kwargs: (5, rotation, translation, mask),
    )

    return essential, rotation, translation


def test_estimate_frame_motion_success(
    frames,
    camera_matrix,
    successful_pipeline,
):
    first, second = frames
    essential, rotation, translation = successful_pipeline

    result = vo.estimate_frame_motion(
        first,
        second,
        camera_matrix,
    )

    assert isinstance(result, vo.CameraMotion)
    assert np.array_equal(result.rotation, rotation)
    assert np.array_equal(result.translation, translation)
    assert np.array_equal(result.essential_matrix, essential)
    assert result.num_matches == 5
    assert result.num_inliers == 5


@pytest.mark.parametrize(
    "frame_name,frame",
    [
        ("frame1", None),
        ("frame2", None),
        ("frame1", np.array([])),
        ("frame2", np.array([])),
        ("frame1", np.zeros((20, 20), dtype=np.uint8)),
        ("frame2", np.zeros((20, 20, 4), dtype=np.uint8)),
        ("frame1", np.zeros((20, 20, 3), dtype=np.float32)),
    ],
)
def test_estimate_frame_motion_invalid_frames(
    frames,
    camera_matrix,
    frame_name,
    frame,
):
    first, second = frames

    if frame_name == "frame1":
        first = frame
    else:
        second = frame

    with pytest.raises(ValueError):
        vo.estimate_frame_motion(first, second, camera_matrix)


def test_estimate_frame_motion_different_dimensions(
    camera_matrix,
):
    first = np.zeros((100, 120, 3), dtype=np.uint8)
    second = np.zeros((90, 120, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="same dimensions"):
        vo.estimate_frame_motion(first, second, camera_matrix)


def test_estimate_frame_motion_invalid_camera_matrix(frames):
    with pytest.raises(ValueError, match="Camera matrix"):
        vo.estimate_frame_motion(*frames, np.eye(4))


def test_estimate_frame_motion_no_descriptors(
    monkeypatch,
    frames,
    camera_matrix,
):
    monkeypatch.setattr(
        vo,
        "detect_orb_features",
        lambda image, n_features: ([], None),
    )

    result = vo.estimate_frame_motion(
        *frames,
        camera_matrix,
    )

    assert result is None


def test_estimate_frame_motion_too_few_matches(
    monkeypatch,
    frames,
    camera_matrix,
):
    keypoints = [
        cv2.KeyPoint(float(i), float(i), 1)
        for i in range(4)
    ]
    descriptors = np.zeros((4, 32), dtype=np.uint8)

    monkeypatch.setattr(
        vo,
        "detect_orb_features",
        lambda image, n_features: (keypoints, descriptors),
    )
    monkeypatch.setattr(
        vo,
        "match_orb_features_knn",
        lambda *args, **kwargs: [
            cv2.DMatch(i, i, 10.0)
            for i in range(4)
        ],
    )

    result = vo.estimate_frame_motion(
        *frames,
        camera_matrix,
    )

    assert result is None


def test_estimate_frame_motion_no_essential_matrix(
    monkeypatch,
    frames,
    camera_matrix,
    successful_pipeline,
):
    monkeypatch.setattr(
        vo,
        "estimate_essential_matrix",
        lambda *args, **kwargs: (None, None),
    )

    result = vo.estimate_frame_motion(
        *frames,
        camera_matrix,
    )

    assert result is None


@pytest.mark.parametrize(
    "essential",
    [
        np.zeros((2, 3)),
        np.zeros((4, 3)),
        np.zeros((3, 4)),
    ],
)
def test_estimate_frame_motion_invalid_essential_shape(
    monkeypatch,
    frames,
    camera_matrix,
    successful_pipeline,
    essential,
):
    monkeypatch.setattr(
        vo,
        "estimate_essential_matrix",
        lambda *args, **kwargs: (essential, None),
    )

    result = vo.estimate_frame_motion(
        *frames,
        camera_matrix,
    )

    assert result is None


def test_estimate_frame_motion_stacked_essential_matrices(
    monkeypatch,
    frames,
    camera_matrix,
    successful_pipeline,
):
    stacked = np.vstack([np.eye(3), np.eye(3) * 2])
    mask = np.ones((5, 1), dtype=np.uint8)
    captured = {}

    monkeypatch.setattr(
        vo,
        "estimate_essential_matrix",
        lambda *args, **kwargs: (stacked, mask),
    )

    def fake_recover(
        essential,
        points1,
        points2,
        matrix,
        inlier_mask=None,
    ):
        captured["essential"] = essential
        return 5, np.eye(3), np.ones((3, 1)), mask

    monkeypatch.setattr(vo, "recover_camera_pose", fake_recover)

    result = vo.estimate_frame_motion(
        *frames,
        camera_matrix,
    )

    assert result is not None
    assert np.array_equal(captured["essential"], np.eye(3))


def test_estimate_frame_motion_invalid_essential_mask(
    monkeypatch,
    frames,
    camera_matrix,
    successful_pipeline,
):
    monkeypatch.setattr(
        vo,
        "estimate_essential_matrix",
        lambda *args, **kwargs: (
            np.eye(3),
            np.ones((4, 1), dtype=np.uint8),
        ),
    )

    result = vo.estimate_frame_motion(
        *frames,
        camera_matrix,
    )

    assert result is None


def test_estimate_frame_motion_no_pose_inliers(
    monkeypatch,
    frames,
    camera_matrix,
    successful_pipeline,
):
    monkeypatch.setattr(
        vo,
        "recover_camera_pose",
        lambda *args, **kwargs: (
            0,
            np.eye(3),
            np.zeros((3, 1)),
            np.zeros((5, 1), dtype=np.uint8),
        ),
    )

    result = vo.estimate_frame_motion(
        *frames,
        camera_matrix,
    )

    assert result is None


def test_estimate_frame_motion_invalid_pose_mask(
    monkeypatch,
    frames,
    camera_matrix,
    successful_pipeline,
):
    monkeypatch.setattr(
        vo,
        "recover_camera_pose",
        lambda *args, **kwargs: (
            5,
            np.eye(3),
            np.ones((3, 1)),
            np.ones((4, 1), dtype=np.uint8),
        ),
    )

    result = vo.estimate_frame_motion(
        *frames,
        camera_matrix,
    )

    assert result is None
