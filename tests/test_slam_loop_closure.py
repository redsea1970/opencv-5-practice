
"""Tests for SLAM loop closure candidate detection."""

import cv2
import numpy as np
import pytest

from opencv_practice.slam_loop_closure import (
    LoopCandidate,
    detect_loop_candidates,
)
from opencv_practice.slam_utils import KeyFrame, SLAMMap


def make_descriptors(seed=42, count=40):
    """Create deterministic random ORB descriptors."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (count, 32), dtype=np.uint8)


def make_keyframe(keyframe_id, descriptors=None):
    """Create a keyframe with deterministic feature data."""
    if descriptors is None:
        descriptors = make_descriptors()

    count = len(descriptors)

    return KeyFrame(
        id=keyframe_id,
        timestamp=float(keyframe_id),
        pose=np.eye(4),
        keypoints=np.zeros((count, 2), dtype=np.float64),
        descriptors=descriptors.copy(),
    )


@pytest.fixture
def loop_map():
    """Create a map containing an old visually similar keyframe."""
    result = SLAMMap()
    result.add_keyframe(make_keyframe(1, make_descriptors(seed=42)))
    result.add_keyframe(make_keyframe(15, make_descriptors(seed=100)))
    return result


def test_loop_candidate_match_count():
    matches = [
        cv2.DMatch(0, 0, 10.0),
        cv2.DMatch(1, 1, 20.0),
    ]

    candidate = LoopCandidate(keyframe_id=3, matches=matches)

    assert candidate.match_count == 2


def test_loop_candidate_mean_distance():
    matches = [
        cv2.DMatch(0, 0, 10.0),
        cv2.DMatch(1, 1, 20.0),
    ]

    candidate = LoopCandidate(keyframe_id=3, matches=matches)

    assert candidate.mean_distance == 15.0


def test_loop_candidate_empty_mean_distance():
    candidate = LoopCandidate(keyframe_id=3, matches=[])

    assert candidate.mean_distance == 0.0


def test_detect_loop_candidates_finds_old_match(loop_map):
    current = make_keyframe(30, make_descriptors(seed=42))

    candidates = detect_loop_candidates(
        current,
        loop_map,
        min_keyframe_gap=10,
        min_matches=10,
    )

    assert len(candidates) == 1
    assert candidates[0].keyframe_id == 1
    assert candidates[0].match_count >= 10


def test_detect_loop_candidates_excludes_recent_keyframes():
    slam_map = SLAMMap()
    slam_map.add_keyframe(make_keyframe(15, make_descriptors(seed=42)))

    current = make_keyframe(20, make_descriptors(seed=42))

    candidates = detect_loop_candidates(
        current,
        slam_map,
        min_keyframe_gap=10,
        min_matches=1,
    )

    assert candidates == []


def test_detect_loop_candidates_excludes_current_and_future():
    slam_map = SLAMMap()
    slam_map.add_keyframe(make_keyframe(20, make_descriptors(seed=42)))
    slam_map.add_keyframe(make_keyframe(30, make_descriptors(seed=42)))

    current = make_keyframe(20, make_descriptors(seed=42))

    candidates = detect_loop_candidates(
        current,
        slam_map,
        min_keyframe_gap=1,
        min_matches=1,
    )

    assert candidates == []


def test_detect_loop_candidates_rejects_insufficient_matches(loop_map):
    current = make_keyframe(30, make_descriptors(seed=42))

    candidates = detect_loop_candidates(
        current,
        loop_map,
        min_keyframe_gap=10,
        min_matches=41,
    )

    assert candidates == []


def test_detect_loop_candidates_limits_results():
    descriptors = make_descriptors(seed=42)
    slam_map = SLAMMap()

    for keyframe_id in (1, 2, 3):
        slam_map.add_keyframe(make_keyframe(keyframe_id, descriptors))

    current = make_keyframe(30, descriptors)

    candidates = detect_loop_candidates(
        current,
        slam_map,
        min_keyframe_gap=10,
        min_matches=10,
        max_candidates=2,
    )

    assert len(candidates) == 2


def test_detect_loop_candidates_sorts_by_match_count():
    descriptors = make_descriptors(seed=42)
    slam_map = SLAMMap()

    slam_map.add_keyframe(make_keyframe(1, descriptors))
    slam_map.add_keyframe(
        make_keyframe(2, descriptors[:25])
    )

    current = make_keyframe(30, descriptors)

    candidates = detect_loop_candidates(
        current,
        slam_map,
        min_keyframe_gap=10,
        min_matches=5,
    )

    assert len(candidates) == 2
    assert candidates[0].match_count >= candidates[1].match_count


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("min_keyframe_gap", 0, "gap"),
        ("min_keyframe_gap", True, "gap"),
        ("min_matches", 0, "matches"),
        ("min_matches", True, "matches"),
        ("max_candidates", 0, "candidates"),
        ("max_candidates", True, "candidates"),
        ("ratio", 0.0, "Ratio"),
        ("ratio", 1.0, "Ratio"),
        ("ratio", True, "Ratio"),
    ],
)
def test_detect_loop_candidates_invalid_parameters(
    loop_map,
    parameter,
    value,
    message,
):
    current = make_keyframe(30, make_descriptors(seed=42))

    with pytest.raises(ValueError, match=message):
        detect_loop_candidates(
            current,
            loop_map,
            **{parameter: value},
        )


@pytest.mark.parametrize(
    ("current", "slam_map"),
    [
        (None, SLAMMap()),
        (make_keyframe(1), None),
        ("bad", SLAMMap()),
        (make_keyframe(1), "bad"),
    ],
)
def test_detect_loop_candidates_invalid_inputs(current, slam_map):
    with pytest.raises(ValueError):
        detect_loop_candidates(current, slam_map)


def test_detect_loop_candidates_empty_descriptors():
    slam_map = SLAMMap()
    slam_map.add_keyframe(
        make_keyframe(1, np.zeros((0, 32), dtype=np.uint8))
    )

    current = make_keyframe(
        30,
        np.zeros((0, 32), dtype=np.uint8),
    )

    candidates = detect_loop_candidates(
        current,
        slam_map,
        min_keyframe_gap=10,
        min_matches=1,
    )

    assert candidates == []
from opencv_practice.slam_loop_closure import (
    LoopCandidate,
    detect_loop_candidates,
    verify_loop_candidate,
)
from opencv_practice.slam_utils import KeyFrame, MapPoint, SLAMMap
def make_geometric_loop_scene():
    """Create a synthetic 3D scene with known camera motion."""
    rng = np.random.default_rng(123)

    camera_matrix = np.array(
        [
            [800.0, 0.0, 320.0],
            [0.0, 800.0, 240.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    object_points = np.column_stack(
        (
            rng.uniform(-2.0, 2.0, 30),
            rng.uniform(-1.5, 1.5, 30),
            rng.uniform(5.0, 10.0, 30),
        )
    )

    rotation_vector = np.array(
        [[0.02], [-0.05], [0.01]],
        dtype=np.float64,
    )
    translation_vector = np.array(
        [[0.3], [-0.1], [0.2]],
        dtype=np.float64,
    )

    image_points, _ = cv2.projectPoints(
        object_points,
        rotation_vector,
        translation_vector,
        camera_matrix,
        None,
    )
    image_points = image_points.reshape(-1, 2)

    descriptors = make_descriptors(seed=123, count=30)

    candidate_keyframe = KeyFrame(
        id=1,
        timestamp=1.0,
        pose=np.eye(4),
        keypoints=image_points.copy(),
        descriptors=descriptors.copy(),
    )

    current_keyframe = KeyFrame(
        id=30,
        timestamp=30.0,
        pose=np.eye(4),
        keypoints=image_points.copy(),
        descriptors=descriptors.copy(),
    )

    slam_map = SLAMMap()
    slam_map.add_keyframe(candidate_keyframe)

    matches = []

    for index, position in enumerate(object_points):
        map_point = MapPoint(
            id=index,
            position=position,
            descriptor=descriptors[index],
        )
        slam_map.add_map_point(map_point)
        slam_map.add_observation(1, index, index)

        matches.append(cv2.DMatch(index, index, 0.0))

    candidate = LoopCandidate(
        keyframe_id=1,
        matches=matches,
    )

    return (
        current_keyframe,
        candidate,
        slam_map,
        camera_matrix,
        rotation_vector,
        translation_vector,
    )


def test_verify_loop_candidate_recovers_camera_pose():
    (
        current,
        candidate,
        slam_map,
        camera_matrix,
        rotation_vector,
        translation_vector,
    ) = make_geometric_loop_scene()

    result = verify_loop_candidate(
        current,
        candidate,
        slam_map,
        camera_matrix,
        min_inliers=10,
    )

    expected_rotation, _ = cv2.Rodrigues(rotation_vector)
    expected_rotation = expected_rotation.T
    expected_translation = (
        -expected_rotation @ translation_vector.reshape(3)
    )

    assert result.success
    assert result.keyframe_id == 1
    assert result.num_matches == 30
    assert result.num_inliers >= 10
    assert result.inlier_ratio >= 0.9
    assert result.pose is not None
    assert np.allclose(
        result.pose[:3, :3],
        expected_rotation,
        atol=1e-3,
    )
    assert np.allclose(
        result.pose[:3, 3],
        expected_translation,
        atol=1e-2,
    )


def test_verify_loop_candidate_rejects_insufficient_correspondences():
    current, candidate, slam_map, camera_matrix, *_ = (
        make_geometric_loop_scene()
    )
    candidate.matches = candidate.matches[:3]

    result = verify_loop_candidate(
        current,
        candidate,
        slam_map,
        camera_matrix,
    )

    assert not result.success
    assert result.pose is None
    assert result.num_matches == 3
    assert result.num_inliers == 0
    assert result.inlier_ratio == 0.0


def test_verify_loop_candidate_ignores_bad_map_points():
    current, candidate, slam_map, camera_matrix, *_ = (
        make_geometric_loop_scene()
    )

    for map_point in list(slam_map.map_points.values())[:25]:
        map_point.is_bad = True

    result = verify_loop_candidate(
        current,
        candidate,
        slam_map,
        camera_matrix,
    )

    assert not result.success
    assert result.num_matches == 5
    assert result.num_inliers == 5


def test_verify_loop_candidate_ignores_missing_map_associations():
    current, candidate, slam_map, camera_matrix, *_ = (
        make_geometric_loop_scene()
    )

    candidate_keyframe = slam_map.keyframes[1]
    candidate_keyframe.map_point_ids.clear()

    result = verify_loop_candidate(
        current,
        candidate,
        slam_map,
        camera_matrix,
    )

    assert not result.success
    assert result.num_matches == 0
    assert result.pose is None


def test_verify_loop_candidate_rejects_unknown_keyframe():
    current, candidate, slam_map, camera_matrix, *_ = (
        make_geometric_loop_scene()
    )
    candidate.keyframe_id = 999

    with pytest.raises(ValueError, match="missing"):
        verify_loop_candidate(
            current,
            candidate,
            slam_map,
            camera_matrix,
        )
@pytest.mark.parametrize(
    ("current", "candidate", "slam_map", "message"),
    [
        (None, LoopCandidate(1, []), SLAMMap(), "KeyFrame"),
        (make_keyframe(30), None, SLAMMap(), "LoopCandidate"),
        (
            make_keyframe(30),
            LoopCandidate(1, []),
            None,
            "SLAMMap",
        ),
    ],
)
def test_verify_loop_candidate_invalid_inputs(
    current,
    candidate,
    slam_map,
    message,
):
    camera_matrix = np.eye(3)

    with pytest.raises(ValueError, match=message):
        verify_loop_candidate(
            current,
            candidate,
            slam_map,
            camera_matrix,
        )


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("min_inliers", 3, "min_inliers"),
        ("min_inliers", True, "min_inliers"),
        ("reprojection_error", 0, "reprojection_error"),
        ("reprojection_error", float("inf"), "reprojection_error"),
        ("reprojection_error", True, "reprojection_error"),
        ("confidence", 0, "confidence"),
        ("confidence", 1, "confidence"),
        ("confidence", True, "confidence"),
        ("iterations_count", 0, "iterations_count"),
        ("iterations_count", True, "iterations_count"),
    ],
)
def test_verify_loop_candidate_invalid_parameters(
    parameter,
    value,
    message,
):
    current, candidate, slam_map, camera_matrix, *_ = (
        make_geometric_loop_scene()
    )

    with pytest.raises(ValueError, match=message):
        verify_loop_candidate(
            current,
            candidate,
            slam_map,
            camera_matrix,
            **{parameter: value},
        )


def test_verify_loop_candidate_skips_out_of_range_matches():
    current, candidate, slam_map, camera_matrix, *_ = (
        make_geometric_loop_scene()
    )

    candidate.matches.append(cv2.DMatch(1000, 1000, 0.0))

    result = verify_loop_candidate(
        current,
        candidate,
        slam_map,
        camera_matrix,
    )

    assert result.success
    assert result.num_matches == 30
    assert result.num_inliers >= 6


def test_verify_loop_candidate_skips_missing_map_points():
    current, candidate, slam_map, camera_matrix, *_ = (
        make_geometric_loop_scene()
    )

    candidate_keyframe = slam_map.keyframes[1]
    candidate_keyframe.map_point_ids[0] = 9999

    result = verify_loop_candidate(
        current,
        candidate,
        slam_map,
        camera_matrix,
    )

    assert result.success
    assert result.num_matches == 29
    assert result.num_inliers >= 6