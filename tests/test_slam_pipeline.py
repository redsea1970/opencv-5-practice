"""Tests for the integrated monocular SLAM pipeline."""

import cv2
import numpy as np
import pytest

from opencv_practice import slam_pipeline
from opencv_practice.slam_loop_closure import (
    LoopCandidate,
    LoopVerificationResult,
)
from opencv_practice.slam_optimization import SLAMOptimizationResult
from opencv_practice.slam_tracking import SLAMTrackingResult
from opencv_practice.slam_utils import KeyFrame, MapPoint, SLAMMap
from opencv_practice.slam_pipeline import SLAMPipeline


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


def make_keyframe(
    keyframe_id=0,
    timestamp=0.0,
    pose=None,
    points=None,
    descriptors=None,
):
    if pose is None:
        pose = np.eye(4, dtype=np.float64)
    if points is None:
        points = np.array([[320.0, 240.0]], dtype=np.float64)
    if descriptors is None:
        descriptors = np.zeros((len(points), 32), dtype=np.uint8)

    return KeyFrame(
        id=keyframe_id,
        timestamp=timestamp,
        pose=pose,
        keypoints=np.asarray(points, dtype=np.float64),
        descriptors=np.asarray(descriptors, dtype=np.uint8),
    )


def make_map():
    slam_map = SLAMMap()
    keyframe = make_keyframe()
    slam_map.add_keyframe(keyframe)
    return slam_map


def success_tracking(pose=None, inliers=20):
    if pose is None:
        pose = np.eye(4, dtype=np.float64)
    return SLAMTrackingResult(
        success=True,
        pose=pose,
        num_matches=25,
        num_inliers=inliers,
    )


def failed_tracking():
    return SLAMTrackingResult(
        success=False,
        pose=None,
        num_matches=0,
        num_inliers=0,
    )


def test_pipeline_initialization_success(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    expected_map = make_map()
    motion = object()

    monkeypatch.setattr(
        slam_pipeline,
        "estimate_frame_motion",
        lambda *args, **kwargs: motion,
    )
    monkeypatch.setattr(
        slam_pipeline,
        "initialize_slam_map",
        lambda *args, **kwargs: expected_map,
    )

    result = pipeline.initialize(
        np.zeros((20, 20), dtype=np.uint8),
        np.zeros((20, 20), dtype=np.uint8),
    )

    assert result is expected_map
    assert pipeline.initialized
    assert pipeline.processed_frames == 2


def test_pipeline_initialization_without_motion(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    monkeypatch.setattr(
        slam_pipeline,
        "estimate_frame_motion",
        lambda *args, **kwargs: None,
    )

    result = pipeline.initialize(
        np.zeros((20, 20), dtype=np.uint8),
        np.zeros((20, 20), dtype=np.uint8),
    )

    assert result is None
    assert not pipeline.initialized


def test_pipeline_initialization_rejects_reinitialization(
    camera_matrix,
):
    pipeline = SLAMPipeline(camera_matrix)
    pipeline.slam_map = make_map()

    with pytest.raises(RuntimeError, match="already initialized"):
        pipeline.initialize(
            np.zeros((20, 20), dtype=np.uint8),
            np.zeros((20, 20), dtype=np.uint8),
        )


@pytest.mark.parametrize(
    "camera",
    [
        np.eye(4),
        np.full((3, 3), np.nan),
        np.array([[0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]]),
    ],
)
def test_invalid_camera_matrix(camera):
    with pytest.raises(ValueError, match="Camera matrix"):
        SLAMPipeline(camera)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_features": 0},
        {"n_features": True},
        {"keyframe_interval": 0},
        {"min_keyframe_inliers": -1},
        {"min_initial_map_points": 0},
        {"min_initial_map_points": 1},
        {"min_initial_map_points": -1},
        {"min_initial_map_points": True},
        {"loop_closure_interval": 0},
        {"optimization_interval": 0},
        {"match_ratio": 1.0},
        {"match_ratio": float("nan")},
        {"max_reprojection_error": 0.0},
        {"min_triangulation_angle": float("inf")},
        {"loop_closure_enabled": 1},
    ],
)
def test_invalid_pipeline_parameters(camera_matrix, kwargs):
    with pytest.raises(ValueError):
        SLAMPipeline(camera_matrix, **kwargs)


def test_process_frame_requires_initialization(camera_matrix):
    pipeline = SLAMPipeline(camera_matrix)

    with pytest.raises(RuntimeError, match="Initialize"):
        pipeline.process_frame(
            np.zeros((20, 20), dtype=np.uint8),
            1.0,
        )


@pytest.mark.parametrize("timestamp", [True, float("nan"), float("inf")])
def test_process_frame_rejects_invalid_timestamp(
    camera_matrix,
    timestamp,
):
    pipeline = SLAMPipeline(camera_matrix)
    pipeline.slam_map = make_map()

    with pytest.raises(ValueError, match="timestamp"):
        pipeline.process_frame(
            np.zeros((20, 20), dtype=np.uint8),
            timestamp,
        )


def test_process_frame_rejects_old_timestamp(camera_matrix):
    pipeline = SLAMPipeline(camera_matrix)
    pipeline.slam_map = make_map()

    with pytest.raises(ValueError, match="newer"):
        pipeline.process_frame(
            np.zeros((20, 20), dtype=np.uint8),
            0.0,
        )


def test_failed_tracking_does_not_change_map(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    pipeline.slam_map = make_map()

    monkeypatch.setattr(
        slam_pipeline,
        "track_frame",
        lambda *args, **kwargs: failed_tracking(),
    )

    result = pipeline.process_frame(
        np.zeros((20, 20), dtype=np.uint8),
        1.0,
    )

    assert not result.tracking.success
    assert not result.keyframe_added
    assert len(pipeline.slam_map.keyframes) == 1
    assert len(pipeline.slam_map.map_points) == 0


def test_process_frame_adds_keyframe(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(
        camera_matrix,
        keyframe_interval=1,
        optimization_interval=100,
    )
    pipeline.slam_map = make_map()

    monkeypatch.setattr(
        slam_pipeline,
        "track_frame",
        lambda *args, **kwargs: success_tracking(),
    )
    monkeypatch.setattr(
        slam_pipeline,
        "detect_orb_features",
        lambda *args, **kwargs: (
            [cv2.KeyPoint(320.0, 240.0, 31)],
            np.zeros((1, 32), dtype=np.uint8),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "_check_loop_closure",
        lambda current: None,
    )
    monkeypatch.setattr(
        pipeline,
        "_grow_map",
        lambda previous, current: 0,
    )

    result = pipeline.process_frame(
        np.zeros((480, 640), dtype=np.uint8),
        1.0,
    )

    assert result.keyframe_added
    assert result.num_new_map_points == 0
    assert len(pipeline.slam_map.keyframes) == 2
    assert pipeline.slam_map.keyframes[1].timestamp == 1.0


def test_process_frame_skips_keyframe_when_no_features(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix, keyframe_interval=1)
    pipeline.slam_map = make_map()

    monkeypatch.setattr(
        slam_pipeline,
        "track_frame",
        lambda *args, **kwargs: success_tracking(),
    )
    monkeypatch.setattr(
        slam_pipeline,
        "detect_orb_features",
        lambda *args, **kwargs: ([], None),
    )

    result = pipeline.process_frame(
        np.zeros((480, 640), dtype=np.uint8),
        1.0,
    )

    assert not result.keyframe_added
    assert len(pipeline.slam_map.keyframes) == 1


def test_process_frame_uses_low_inlier_keyframe_trigger(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(
        camera_matrix,
        keyframe_interval=10,
        min_keyframe_inliers=10,
        optimization_interval=100,
    )
    pipeline.slam_map = make_map()

    monkeypatch.setattr(
        slam_pipeline,
        "track_frame",
        lambda *args, **kwargs: success_tracking(inliers=5),
    )
    monkeypatch.setattr(
        slam_pipeline,
        "detect_orb_features",
        lambda *args, **kwargs: (
            [cv2.KeyPoint(320.0, 240.0, 31)],
            np.zeros((1, 32), dtype=np.uint8),
        ),
    )
    monkeypatch.setattr(pipeline, "_check_loop_closure", lambda current: None)
    monkeypatch.setattr(pipeline, "_grow_map", lambda previous, current: 0)

    result = pipeline.process_frame(
        np.zeros((480, 640), dtype=np.uint8),
        1.0,
    )

    assert result.keyframe_added


def test_grow_map_transfers_existing_observation(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    slam_map = make_map()
    pipeline.slam_map = slam_map
    previous = slam_map.keyframes[0]

    map_point = MapPoint(
        id=0,
        position=np.array([0.0, 0.0, 5.0]),
        descriptor=np.zeros(32, dtype=np.uint8),
    )
    slam_map.add_map_point(map_point)
    slam_map.add_observation(0, 0, 0)

    current = make_keyframe(
        keyframe_id=1,
        timestamp=1.0,
    )
    slam_map.add_keyframe(current)

    monkeypatch.setattr(
        slam_pipeline,
        "match_orb_features_knn",
        lambda *args, **kwargs: [cv2.DMatch(0, 0, 0.0)],
    )

    added = pipeline._grow_map(previous, current)

    assert added == 0
    assert current.map_point_ids == {0: 0}
    assert map_point.observations == {0: 0, 1: 0}


def test_grow_map_does_not_retriangulate_bad_association(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    slam_map = make_map()
    pipeline.slam_map = slam_map
    previous = slam_map.keyframes[0]

    map_point = MapPoint(
        id=0,
        position=np.array([0.0, 0.0, 5.0]),
        descriptor=np.zeros(32, dtype=np.uint8),
        is_bad=True,
    )
    slam_map.add_map_point(map_point)
    slam_map.add_observation(0, 0, 0)

    current = make_keyframe(keyframe_id=1, timestamp=1.0)
    slam_map.add_keyframe(current)

    monkeypatch.setattr(
        slam_pipeline,
        "match_orb_features_knn",
        lambda *args, **kwargs: [cv2.DMatch(0, 0, 0.0)],
    )
    monkeypatch.setattr(
        pipeline,
        "_triangulate_match",
        lambda *args: pytest.fail("Bad association must not be triangulated"),
    )

    assert pipeline._grow_map(previous, current) == 0


def test_triangulate_match_creates_valid_point(camera_matrix):
    pipeline = SLAMPipeline(camera_matrix)
    pipeline.slam_map = make_map()

    previous = make_keyframe(
        keyframe_id=0,
        timestamp=0.0,
        points=np.array([[320.0, 240.0]]),
    )
    pose = np.eye(4)
    pose[0, 3] = 1.0
    current = make_keyframe(
        keyframe_id=1,
        timestamp=1.0,
        pose=pose,
        points=np.array([[220.0, 240.0]]),
    )

    point = pipeline._triangulate_match(
        previous,
        current,
        cv2.DMatch(0, 0, 0.0),
    )

    assert point is not None
    assert np.allclose(point, [0.0, 0.0, 5.0], atol=1e-5)


def test_triangulate_match_rejects_zero_baseline(camera_matrix):
    pipeline = SLAMPipeline(camera_matrix)
    pipeline.slam_map = make_map()
    previous = make_keyframe()
    current = make_keyframe(keyframe_id=1, timestamp=1.0)

    assert pipeline._triangulate_match(
        previous,
        current,
        cv2.DMatch(0, 0, 0.0),
    ) is None


def test_grow_map_adds_new_map_point(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    slam_map = make_map()
    pipeline.slam_map = slam_map
    previous = slam_map.keyframes[0]

    pose = np.eye(4)
    pose[0, 3] = 1.0
    current = make_keyframe(
        keyframe_id=1,
        timestamp=1.0,
        pose=pose,
        points=np.array([[220.0, 240.0]]),
    )
    slam_map.add_keyframe(current)

    previous.keypoints[0] = [320.0, 240.0]

    monkeypatch.setattr(
        slam_pipeline,
        "match_orb_features_knn",
        lambda *args, **kwargs: [cv2.DMatch(0, 0, 0.0)],
    )

    added = pipeline._grow_map(previous, current)

    assert added == 1
    assert len(slam_map.map_points) == 1
    assert slam_map.keyframes[0].map_point_ids == {0: 0}
    assert slam_map.keyframes[1].map_point_ids == {0: 0}
    assert slam_map.map_points[0].observations == {0: 0, 1: 0}


def test_loop_closure_verification_success(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(
        camera_matrix,
        loop_closure_interval=1,
    )
    slam_map = make_map()
    pipeline.slam_map = slam_map

    current = make_keyframe(keyframe_id=10, timestamp=10.0)
    candidate = LoopCandidate(keyframe_id=0, matches=[])

    expected = LoopVerificationResult(
        keyframe_id=0,
        success=True,
        pose=np.eye(4),
        num_matches=10,
        num_inliers=9,
        inlier_ratio=0.9,
    )

    monkeypatch.setattr(
        slam_pipeline,
        "detect_loop_candidates",
        lambda *args, **kwargs: [candidate],
    )
    monkeypatch.setattr(
        slam_pipeline,
        "verify_loop_candidate",
        lambda *args, **kwargs: expected,
    )

    assert pipeline._check_loop_closure(current) is expected


def test_loop_closure_disabled(camera_matrix, monkeypatch):
    pipeline = SLAMPipeline(
        camera_matrix,
        loop_closure_enabled=False,
    )
    pipeline.slam_map = make_map()
    current = make_keyframe(keyframe_id=10, timestamp=10.0)

    monkeypatch.setattr(
        slam_pipeline,
        "detect_loop_candidates",
        lambda *args, **kwargs: pytest.fail("Detection should be skipped"),
    )

    assert pipeline._check_loop_closure(current) is None


def test_loop_closure_skips_non_interval_keyframe(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(
        camera_matrix,
        loop_closure_interval=5,
    )
    pipeline.slam_map = make_map()
    current = make_keyframe(keyframe_id=11, timestamp=11.0)

    monkeypatch.setattr(
        slam_pipeline,
        "detect_loop_candidates",
        lambda *args, **kwargs: pytest.fail("Detection should be skipped"),
    )

    assert pipeline._check_loop_closure(current) is None


def test_loop_closure_returns_none_without_candidates(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(
        camera_matrix,
        loop_closure_interval=1,
    )
    pipeline.slam_map = make_map()
    current = make_keyframe(keyframe_id=10, timestamp=10.0)

    monkeypatch.setattr(
        slam_pipeline,
        "detect_loop_candidates",
        lambda *args, **kwargs: [],
    )

    assert pipeline._check_loop_closure(current) is None


def test_loop_closure_continues_after_failed_candidate(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(
        camera_matrix,
        loop_closure_interval=1,
    )
    pipeline.slam_map = make_map()
    current = make_keyframe(keyframe_id=10, timestamp=10.0)
    candidates = [
        LoopCandidate(keyframe_id=0, matches=[]),
        LoopCandidate(keyframe_id=0, matches=[]),
    ]
    failed = LoopVerificationResult(0, False, None, 5, 2, 0.4)
    successful = LoopVerificationResult(
        0, True, np.eye(4), 8, 8, 1.0
    )
    results = iter([failed, successful])

    monkeypatch.setattr(
        slam_pipeline,
        "detect_loop_candidates",
        lambda *args, **kwargs: candidates,
    )
    monkeypatch.setattr(
        slam_pipeline,
        "verify_loop_candidate",
        lambda *args, **kwargs: next(results),
    )

    assert pipeline._check_loop_closure(current) is successful


def test_optimization_is_called_on_interval(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(
        camera_matrix,
        keyframe_interval=1,
        optimization_interval=3,
        loop_closure_enabled=False,
    )
    pipeline.slam_map = make_map()

    monkeypatch.setattr(
        slam_pipeline,
        "track_frame",
        lambda *args, **kwargs: success_tracking(),
    )
    monkeypatch.setattr(
        slam_pipeline,
        "detect_orb_features",
        lambda *args, **kwargs: (
            [cv2.KeyPoint(320.0, 240.0, 31)],
            np.zeros((1, 32), dtype=np.uint8),
        ),
    )
    monkeypatch.setattr(pipeline, "_grow_map", lambda previous, current: 0)

    expected = SLAMOptimizationResult(
        True, 1.0, 0.5, 3, 10, 20, "ok"
    )
    calls = []
    monkeypatch.setattr(
        slam_pipeline,
        "optimize_slam_map",
        lambda *args, **kwargs: calls.append(True) or expected,
    )

    # The initialized map has one keyframe; the new one makes two.
    first = pipeline.process_frame(
        np.zeros((480, 640), dtype=np.uint8),
        1.0,
    )
    assert first.optimization is None

    second = pipeline.process_frame(
        np.zeros((480, 640), dtype=np.uint8),
        2.0,
    )
    assert second.optimization is expected
    assert calls == [True]


def test_optimization_value_error_is_ignored(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(
        camera_matrix,
        keyframe_interval=1,
        optimization_interval=2,
        loop_closure_enabled=False,
    )
    pipeline.slam_map = make_map()

    monkeypatch.setattr(
        slam_pipeline,
        "track_frame",
        lambda *args, **kwargs: success_tracking(),
    )
    monkeypatch.setattr(
        slam_pipeline,
        "detect_orb_features",
        lambda *args, **kwargs: (
            [cv2.KeyPoint(320.0, 240.0, 31)],
            np.zeros((1, 32), dtype=np.uint8),
        ),
    )
    monkeypatch.setattr(pipeline, "_grow_map", lambda previous, current: 0)
    monkeypatch.setattr(
        slam_pipeline,
        "optimize_slam_map",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("not ready")),
    )

    result = pipeline.process_frame(
        np.zeros((480, 640), dtype=np.uint8),
        1.0,
    )

    assert result.keyframe_added
    assert result.optimization is None


def test_pipeline_initialization_when_map_creation_fails(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    monkeypatch.setattr(
        slam_pipeline,
        "estimate_frame_motion",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        slam_pipeline,
        "initialize_slam_map",
        lambda *args, **kwargs: None,
    )

    result = pipeline.initialize(
        np.zeros((20, 20), dtype=np.uint8),
        np.zeros((20, 20), dtype=np.uint8),
    )

    assert result is None
    assert not pipeline.initialized


def test_process_frame_skips_keyframe_when_interval_not_reached(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix, keyframe_interval=5)
    pipeline.slam_map = make_map()
    monkeypatch.setattr(
        slam_pipeline,
        "track_frame",
        lambda *args, **kwargs: success_tracking(),
    )

    result = pipeline.process_frame(
        np.zeros((20, 20), dtype=np.uint8),
        1.0,
    )

    assert result.tracking.success
    assert not result.keyframe_added
    assert len(pipeline.slam_map.keyframes) == 1


def test_process_frame_applies_verified_loop_pose(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(
        camera_matrix,
        keyframe_interval=1,
        optimization_interval=100,
    )
    pipeline.slam_map = make_map()

    loop_pose = np.eye(4)
    loop_pose[0, 3] = 2.0
    loop_result = LoopVerificationResult(
        keyframe_id=0,
        success=True,
        pose=loop_pose,
        num_matches=10,
        num_inliers=9,
        inlier_ratio=0.9,
    )

    monkeypatch.setattr(
        slam_pipeline,
        "track_frame",
        lambda *args, **kwargs: success_tracking(),
    )
    monkeypatch.setattr(
        slam_pipeline,
        "detect_orb_features",
        lambda *args, **kwargs: (
            [cv2.KeyPoint(320.0, 240.0, 31)],
            np.zeros((1, 32), dtype=np.uint8),
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "_check_loop_closure",
        lambda current: loop_result,
    )
    monkeypatch.setattr(
        pipeline,
        "_grow_map",
        lambda previous, current: 0,
    )

    result = pipeline.process_frame(
        np.zeros((480, 640), dtype=np.uint8),
        1.0,
    )

    assert result.loop_closure is loop_result
    assert np.array_equal(
        pipeline.slam_map.keyframes[1].pose,
        loop_pose,
    )


def test_grow_map_returns_zero_without_matches(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    slam_map = make_map()
    pipeline.slam_map = slam_map
    previous = slam_map.keyframes[0]
    current = make_keyframe(keyframe_id=1, timestamp=1.0)
    slam_map.add_keyframe(current)

    monkeypatch.setattr(
        slam_pipeline,
        "match_orb_features_knn",
        lambda *args, **kwargs: [],
    )

    assert pipeline._grow_map(previous, current) == 0


def test_grow_map_skips_out_of_range_match(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    slam_map = make_map()
    pipeline.slam_map = slam_map
    previous = slam_map.keyframes[0]
    current = make_keyframe(keyframe_id=1, timestamp=1.0)
    slam_map.add_keyframe(current)

    monkeypatch.setattr(
        slam_pipeline,
        "match_orb_features_knn",
        lambda *args, **kwargs: [cv2.DMatch(99, 0, 0.0)],
    )
    monkeypatch.setattr(
        pipeline,
        "_triangulate_match",
        lambda *args: pytest.fail("Invalid match must be skipped"),
    )

    assert pipeline._grow_map(previous, current) == 0


def test_grow_map_skips_failed_triangulation(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    slam_map = make_map()
    pipeline.slam_map = slam_map
    previous = slam_map.keyframes[0]
    pose = np.eye(4)
    pose[0, 3] = 1.0
    current = make_keyframe(
        keyframe_id=1,
        timestamp=1.0,
        pose=pose,
    )
    slam_map.add_keyframe(current)

    monkeypatch.setattr(
        slam_pipeline,
        "match_orb_features_knn",
        lambda *args, **kwargs: [cv2.DMatch(0, 0, 0.0)],
    )
    monkeypatch.setattr(
        pipeline,
        "_triangulate_match",
        lambda *args: None,
    )

    assert pipeline._grow_map(previous, current) == 0
    assert not slam_map.map_points


def test_triangulate_match_rejects_low_parallax(camera_matrix):
    pipeline = SLAMPipeline(camera_matrix)
    pipeline.slam_map = make_map()
    previous = make_keyframe(
        points=np.array([[320.0, 240.0]]),
    )
    pose = np.eye(4)
    pose[0, 3] = 1.0
    current = make_keyframe(
        keyframe_id=1,
        timestamp=1.0,
        pose=pose,
        points=np.array([[320.0, 240.0]]),
    )

    assert pipeline._triangulate_match(
        previous,
        current,
        cv2.DMatch(0, 0, 0.0),
    ) is None


@pytest.mark.parametrize(
    "homogeneous",
    [
        np.array([0.0, 0.0, 5.0, 0.0]),
        np.array([np.nan, 0.0, 5.0, 1.0]),
    ],
)
def test_triangulate_match_rejects_invalid_homogeneous_point(
    camera_matrix,
    monkeypatch,
    homogeneous,
):
    pipeline = SLAMPipeline(camera_matrix)
    pipeline.slam_map = make_map()
    previous = make_keyframe(
        points=np.array([[320.0, 240.0]]),
    )
    pose = np.eye(4)
    pose[0, 3] = 1.0
    current = make_keyframe(
        keyframe_id=1,
        timestamp=1.0,
        pose=pose,
        points=np.array([[220.0, 240.0]]),
    )
    monkeypatch.setattr(
        slam_pipeline.cv2,
        "triangulatePoints",
        lambda *args: homogeneous.reshape(4, 1),
    )

    assert pipeline._triangulate_match(
        previous,
        current,
        cv2.DMatch(0, 0, 0.0),
    ) is None


def test_triangulate_match_rejects_negative_depth(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix)
    pipeline.slam_map = make_map()
    previous = make_keyframe(
        points=np.array([[320.0, 240.0]]),
    )
    pose = np.eye(4)
    pose[0, 3] = 1.0
    current = make_keyframe(
        keyframe_id=1,
        timestamp=1.0,
        pose=pose,
        points=np.array([[220.0, 240.0]]),
    )
    monkeypatch.setattr(
        slam_pipeline.cv2,
        "triangulatePoints",
        lambda *args: np.array(
            [[0.0], [0.0], [-5.0], [1.0]],
        ),
    )

    assert pipeline._triangulate_match(
        previous,
        current,
        cv2.DMatch(0, 0, 0.0),
    ) is None


def test_triangulate_match_rejects_high_reprojection_error(
    camera_matrix,
    monkeypatch,
):
    pipeline = SLAMPipeline(camera_matrix, max_reprojection_error=4.0)
    pipeline.slam_map = make_map()
    previous = make_keyframe(
        points=np.array([[320.0, 240.0]]),
    )
    pose = np.eye(4)
    pose[0, 3] = 1.0
    current = make_keyframe(
        keyframe_id=1,
        timestamp=1.0,
        pose=pose,
        points=np.array([[230.0, 240.0]]),
    )
    monkeypatch.setattr(
        slam_pipeline.cv2,
        "triangulatePoints",
        lambda *args: np.array(
            [[0.0], [0.0], [5.0], [1.0]],
        ),
    )

    assert pipeline._triangulate_match(
        previous,
        current,
        cv2.DMatch(0, 0, 0.0),
    ) is None
