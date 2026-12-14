import numpy as np

from opencv_practice.slam_optimization import _collect_observations
from opencv_practice.slam_utils import KeyFrame, MapPoint, SLAMMap


def create_test_map():
    slam_map = SLAMMap()

    pose = np.eye(4, dtype=np.float64)
    keypoints = np.array(
        [[100.0, 120.0], [200.0, 220.0], [300.0, 320.0]],
        dtype=np.float64,
    )
    descriptors = np.zeros((3, 32), dtype=np.uint8)

    slam_map.add_keyframe(
        KeyFrame(
            id=0,
            timestamp=0.0,
            pose=pose,
            keypoints=keypoints,
            descriptors=descriptors,
        )
    )

    for point_id in range(3):
        slam_map.add_map_point(
            MapPoint(
                id=point_id,
                position=np.array(
                    [float(point_id), 0.0, 5.0],
                    dtype=np.float64,
                ),
                descriptor=np.zeros(32, dtype=np.uint8),
            )
        )
        slam_map.add_observation(0, point_id, point_id)

    return slam_map


def test_collect_observations_returns_consistent_arrays():
    slam_map = create_test_map()

    (
        keyframe_ids,
        map_point_ids,
        keyframe_indices,
        map_point_indices,
        points_2d,
    ) = _collect_observations(slam_map)

    assert keyframe_ids == [0]
    assert map_point_ids == [0, 1, 2]
    assert np.array_equal(keyframe_indices, [0, 0, 0])
    assert np.array_equal(map_point_indices, [0, 1, 2])
    assert np.array_equal(
        points_2d,
        [[100.0, 120.0], [200.0, 220.0], [300.0, 320.0]],
    )


def test_collect_observations_skips_bad_map_points():
    slam_map = create_test_map()
    slam_map.map_points[1].is_bad = True

    result = _collect_observations(slam_map)

    assert result[1] == [0, 2]
    assert result[4].shape == (2, 2)


def test_collect_observations_skips_missing_keyframes():
    slam_map = create_test_map()
    slam_map.map_points[1].observations[99] = 0

    result = _collect_observations(slam_map)

    assert result[1] == [0, 1, 2]
    assert result[2].shape == (3,)
    assert result[4].shape == (3, 2)


def test_collect_observations_skips_inconsistent_associations():
    slam_map = create_test_map()
    slam_map.keyframes[0].map_point_ids[1] = 2

    result = _collect_observations(slam_map)

    assert result[1] == [0, 2]
    assert np.array_equal(result[4], [[100.0, 120.0], [300.0, 320.0]])


def test_collect_observations_rejects_invalid_map():
    try:
        _collect_observations(None)
    except ValueError as error:
        assert str(error) == "Expected a SLAMMap instance"
    else:
        raise AssertionError("Expected ValueError")


def create_camera_matrix():
    return np.array(
        [
            [500.0, 0.0, 320.0],
            [0.0, 500.0, 240.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def test_reprojection_residuals_are_zero_for_exact_projection():
    from opencv_practice.slam_optimization import _reprojection_residuals

    poses = np.eye(4, dtype=np.float64)[None, :, :]
    points_3d = np.array(
        [[0.0, 0.0, 5.0], [1.0, 0.5, 5.0], [-1.0, -0.5, 4.0]]
    )
    observed_points = np.array(
        [[320.0, 240.0], [420.0, 290.0], [195.0, 177.5]]
    )

    residuals = _reprojection_residuals(
        poses,
        points_3d,
        np.array([0, 0, 0]),
        np.array([0, 1, 2]),
        observed_points,
        create_camera_matrix(),
    )

    np.testing.assert_allclose(residuals, 0.0, atol=1e-10)


def test_reprojection_residuals_use_camera_to_world_pose():
    from opencv_practice.slam_optimization import _reprojection_residuals

    pose = np.eye(4, dtype=np.float64)
    pose[0, 3] = 1.0

    points_3d = np.array([[1.0, 0.0, 5.0]])
    observed_points = np.array([[320.0, 240.0]])

    residuals = _reprojection_residuals(
        pose[None, :, :],
        points_3d,
        np.array([0]),
        np.array([0]),
        observed_points,
        create_camera_matrix(),
    )

    np.testing.assert_allclose(residuals, 0.0, atol=1e-10)


def test_reprojection_residuals_return_pixel_differences():
    from opencv_practice.slam_optimization import _reprojection_residuals

    poses = np.eye(4, dtype=np.float64)[None, :, :]
    points_3d = np.array([[0.0, 0.0, 5.0]])
    observed_points = np.array([[322.0, 237.0]])

    residuals = _reprojection_residuals(
        poses,
        points_3d,
        np.array([0]),
        np.array([0]),
        observed_points,
        create_camera_matrix(),
    )

    np.testing.assert_allclose(residuals, [-2.0, 3.0])


def test_reprojection_residuals_reject_invalid_pose_shape():
    import pytest

    from opencv_practice.slam_optimization import _reprojection_residuals

    with pytest.raises(ValueError, match="Poses must have shape"):
        _reprojection_residuals(
            np.eye(3),
            np.array([[0.0, 0.0, 5.0]]),
            np.array([0]),
            np.array([0]),
            np.array([[320.0, 240.0]]),
            create_camera_matrix(),
        )


def test_reprojection_residuals_reject_out_of_bounds_indices():
    import pytest

    from opencv_practice.slam_optimization import _reprojection_residuals

    with pytest.raises(ValueError, match="out of bounds"):
        _reprojection_residuals(
            np.eye(4, dtype=np.float64)[None, :, :],
            np.array([[0.0, 0.0, 5.0]]),
            np.array([1]),
            np.array([0]),
            np.array([[320.0, 240.0]]),
            create_camera_matrix(),
        )


def test_reprojection_residuals_reject_points_behind_camera():
    import pytest

    from opencv_practice.slam_optimization import _reprojection_residuals

    with pytest.raises(ValueError, match="in front of the camera"):
        _reprojection_residuals(
            np.eye(4, dtype=np.float64)[None, :, :],
            np.array([[0.0, 0.0, -5.0]]),
            np.array([0]),
            np.array([0]),
            np.array([[320.0, 240.0]]),
            create_camera_matrix(),
        )


def _create_two_keyframe_map():
    import numpy as np
    from opencv_practice.slam_utils import KeyFrame, MapPoint, SLAMMap

    camera_matrix = np.array([
        [500.0, 0.0, 320.0],
        [0.0, 500.0, 240.0],
        [0.0, 0.0, 1.0],
    ])

    points = np.array([
        [-1.0, -0.5, 5.0],
        [-0.5, 0.5, 6.0],
        [0.0, -0.3, 4.5],
        [0.5, 0.4, 5.5],
        [1.0, -0.2, 6.5],
        [1.2, 0.6, 5.0],
        [-1.2, 0.7, 6.0],
        [0.3, 0.8, 7.0],
    ])

    def project(world_points, center):
        camera_points = world_points - center
        projected = (camera_matrix @ camera_points.T).T
        return projected[:, :2] / projected[:, 2:3]

    slam_map = SLAMMap()
    centers = [
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    ]

    for frame_id, center in enumerate(centers):
        pose = np.eye(4)
        pose[:3, 3] = center
        slam_map.add_keyframe(
            KeyFrame(
                id=frame_id,
                timestamp=float(frame_id),
                pose=pose,
                keypoints=project(points, center),
                descriptors=np.zeros((len(points), 32), dtype=np.uint8),
            )
        )

    rng = np.random.default_rng(42)
    noisy_points = points + rng.normal(0.0, 0.08, points.shape)

    for point_id, point in enumerate(noisy_points):
        slam_map.add_map_point(
            MapPoint(
                id=point_id,
                position=point.copy(),
                descriptor=np.zeros(32, dtype=np.uint8),
            )
        )
        for frame_id in range(2):
            slam_map.add_observation(frame_id, point_id, point_id)

    return slam_map, camera_matrix


def test_optimize_slam_map_reduces_reprojection_error():
    import numpy as np
    from opencv_practice.slam_optimization import optimize_slam_map

    slam_map, camera_matrix = _create_two_keyframe_map()
    first_pose_before = slam_map.keyframes[0].pose.copy()
    baseline_before = np.linalg.norm(
        slam_map.keyframes[1].pose[:3, 3] - first_pose_before[:3, 3]
    )

    result = optimize_slam_map(slam_map, camera_matrix, max_nfev=300)

    baseline_after = np.linalg.norm(
        slam_map.keyframes[1].pose[:3, 3]
        - slam_map.keyframes[0].pose[:3, 3]
    )

    assert result.success
    assert result.final_rmse < result.initial_rmse
    assert result.num_keyframes == 2
    assert result.num_map_points == 8
    assert result.num_observations == 16
    assert np.allclose(slam_map.keyframes[0].pose, first_pose_before)
    assert np.isclose(baseline_after, baseline_before, atol=1e-8)


def test_optimize_slam_map_keeps_map_unchanged_on_failure(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    import opencv_practice.slam_optimization as optimization

    slam_map, camera_matrix = _create_two_keyframe_map()

    poses_before = {
        keyframe_id: keyframe.pose.copy()
        for keyframe_id, keyframe in slam_map.keyframes.items()
    }
    points_before = {
        point_id: point.position.copy()
        for point_id, point in slam_map.map_points.items()
    }

    def failed_optimizer(fun, x0, **kwargs):
        return SimpleNamespace(
            success=False,
            x=x0.copy(),
            message="Forced optimization failure",
        )

    monkeypatch.setattr(optimization, "least_squares", failed_optimizer)

    result = optimization.optimize_slam_map(slam_map, camera_matrix)

    assert not result.success
    assert result.message == "Forced optimization failure"

    for keyframe_id, pose in poses_before.items():
        assert np.array_equal(slam_map.keyframes[keyframe_id].pose, pose)

    for point_id, position in points_before.items():
        assert np.array_equal(
            slam_map.map_points[point_id].position,
            position,
        )



def test_collect_observations_skips_out_of_range_keypoint():
    slam_map = create_test_map()
    slam_map.map_points[0].observations[0] = 99
    slam_map.keyframes[0].map_point_ids[99] = 0

    result = _collect_observations(slam_map)

    assert result[1] == [1, 2]


def test_reprojection_residuals_reject_invalid_points_shape():
    import pytest
    from opencv_practice.slam_optimization import _reprojection_residuals

    with pytest.raises(ValueError, match="3D points must have shape"):
        _reprojection_residuals(
            np.eye(4)[None, :, :],
            np.array([[0.0, 0.0]]),
            np.array([0]),
            np.array([0]),
            np.array([[320.0, 240.0]]),
            create_camera_matrix(),
        )


def test_reprojection_residuals_reject_mismatched_indices():
    import pytest
    from opencv_practice.slam_optimization import _reprojection_residuals

    with pytest.raises(ValueError, match="matching 1D arrays"):
        _reprojection_residuals(
            np.eye(4)[None, :, :],
            np.array([[0.0, 0.0, 5.0]]),
            np.array([0, 0]),
            np.array([0]),
            np.array([[320.0, 240.0], [320.0, 240.0]]),
            create_camera_matrix(),
        )


def test_reprojection_residuals_reject_invalid_observed_shape():
    import pytest
    from opencv_practice.slam_optimization import _reprojection_residuals

    with pytest.raises(ValueError, match="Observed points must have shape"):
        _reprojection_residuals(
            np.eye(4)[None, :, :],
            np.array([[0.0, 0.0, 5.0]]),
            np.array([0]),
            np.array([0]),
            np.array([[320.0, 240.0, 1.0]]),
            create_camera_matrix(),
        )


def test_reprojection_residuals_reject_non_finite_values():
    import pytest
    from opencv_practice.slam_optimization import _reprojection_residuals

    with pytest.raises(ValueError, match="finite values"):
        _reprojection_residuals(
            np.eye(4)[None, :, :],
            np.array([[np.nan, 0.0, 5.0]]),
            np.array([0]),
            np.array([0]),
            np.array([[320.0, 240.0]]),
            create_camera_matrix(),
        )


def test_reprojection_residuals_reject_non_homogeneous_pose():
    import pytest
    from opencv_practice.slam_optimization import _reprojection_residuals

    pose = np.eye(4)
    pose[3, 0] = 1.0

    with pytest.raises(ValueError, match="homogeneous transformations"):
        _reprojection_residuals(
            pose[None, :, :],
            np.array([[0.0, 0.0, 5.0]]),
            np.array([0]),
            np.array([0]),
            np.array([[320.0, 240.0]]),
            create_camera_matrix(),
        )


def test_reprojection_residuals_return_empty_for_no_observations():
    from opencv_practice.slam_optimization import _reprojection_residuals

    residuals = _reprojection_residuals(
        np.eye(4)[None, :, :],
        np.array([[0.0, 0.0, 5.0]]),
        np.array([], dtype=int),
        np.array([], dtype=int),
        np.empty((0, 2)),
        create_camera_matrix(),
    )

    assert residuals.shape == (0,)


def test_optimize_slam_map_rejects_invalid_map():
    import pytest
    from opencv_practice.slam_optimization import optimize_slam_map

    with pytest.raises(ValueError, match="Expected a SLAMMap"):
        optimize_slam_map(None, create_camera_matrix())


def test_optimize_slam_map_rejects_invalid_max_nfev():
    import pytest
    from opencv_practice.slam_optimization import optimize_slam_map

    slam_map, camera_matrix = _create_two_keyframe_map()

    for value in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="max_nfev"):
            optimize_slam_map(slam_map, camera_matrix, max_nfev=value)


def test_optimize_slam_map_rejects_unsupported_loss():
    import pytest
    from opencv_practice.slam_optimization import optimize_slam_map

    slam_map, camera_matrix = _create_two_keyframe_map()

    with pytest.raises(ValueError, match="Unsupported optimization loss"):
        optimize_slam_map(slam_map, camera_matrix, loss="unknown")


def test_optimize_slam_map_rejects_invalid_f_scale():
    import pytest
    from opencv_practice.slam_optimization import optimize_slam_map

    slam_map, camera_matrix = _create_two_keyframe_map()

    for value in (0, -1, np.nan, True):
        with pytest.raises(ValueError, match="f_scale"):
            optimize_slam_map(slam_map, camera_matrix, f_scale=value)


def test_optimize_slam_map_requires_two_observed_keyframes():
    import pytest
    from opencv_practice.slam_optimization import optimize_slam_map

    with pytest.raises(ValueError, match="At least two observed keyframes"):
        optimize_slam_map(create_test_map(), create_camera_matrix())


def test_optimize_slam_map_requires_enough_points():
    import pytest
    from opencv_practice.slam_optimization import optimize_slam_map

    slam_map, camera_matrix = _create_two_keyframe_map()

    for point_id in list(slam_map.map_points)[2:]:
        slam_map.map_points[point_id].is_bad = True

    with pytest.raises(ValueError, match="At least three points"):
        optimize_slam_map(slam_map, camera_matrix)


def test_optimize_slam_map_rejects_invalid_rotation():
    import pytest
    from opencv_practice.slam_optimization import optimize_slam_map

    slam_map, camera_matrix = _create_two_keyframe_map()
    slam_map.keyframes[1].pose[0, 0] = 2.0

    with pytest.raises(ValueError, match="valid rotation matrices"):
        optimize_slam_map(slam_map, camera_matrix)


def test_optimize_slam_map_rejects_zero_baseline():
    import pytest
    from opencv_practice.slam_optimization import optimize_slam_map

    slam_map, camera_matrix = _create_two_keyframe_map()
    slam_map.keyframes[1].pose[:3, 3] = 0.0

    with pytest.raises(ValueError, match="distinct centers"):
        optimize_slam_map(slam_map, camera_matrix)


def test_optimize_slam_map_handles_optimizer_exception(monkeypatch):
    import opencv_practice.slam_optimization as optimization

    slam_map, camera_matrix = _create_two_keyframe_map()

    def failing_optimizer(*args, **kwargs):
        raise ValueError("Synthetic optimizer failure")

    monkeypatch.setattr(optimization, "least_squares", failing_optimizer)

    result = optimization.optimize_slam_map(slam_map, camera_matrix)

    assert not result.success
    assert result.final_rmse == result.initial_rmse
    assert result.message == "Synthetic optimizer failure"
def test_optimize_slam_map_with_three_keyframes():
    from opencv_practice.slam_optimization import optimize_slam_map

    slam_map, camera_matrix = _create_two_keyframe_map()

    center = np.array([0.0, 1.0, 0.0])
    pose = np.eye(4)
    pose[:3, 3] = center

    points = np.array([
        point.position
        for point in slam_map.map_points.values()
    ])

    camera_points = points - center
    projected = (camera_matrix @ camera_points.T).T
    keypoints = projected[:, :2] / projected[:, 2:3]

    slam_map.add_keyframe(
        KeyFrame(
            id=2,
            timestamp=2.0,
            pose=pose,
            keypoints=keypoints,
            descriptors=np.zeros((len(points), 32), dtype=np.uint8),
        )
    )

    for point_id in slam_map.map_points:
        slam_map.add_observation(2, point_id, point_id)

    first_pose_before = slam_map.keyframes[0].pose.copy()

    result = optimize_slam_map(
        slam_map,
        camera_matrix,
        max_nfev=500,
    )

    assert result.success
    assert result.num_keyframes == 3
    assert result.num_map_points == 8
    assert result.num_observations == 24
    assert result.final_rmse < result.initial_rmse
    assert np.array_equal(
        slam_map.keyframes[0].pose,
        first_pose_before,
    )