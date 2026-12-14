"""Bundle Adjustment optimization for monocular SLAM."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from opencv_practice.slam_utils import SLAMMap
from opencv_practice.visual_odometry import _validate_camera_matrix


@dataclass(frozen=True)
class SLAMOptimizationResult:
    """Result of SLAM map optimization."""

    success: bool
    initial_rmse: float
    final_rmse: float
    num_keyframes: int
    num_map_points: int
    num_observations: int
    message: str


def _collect_observations(
    slam_map: SLAMMap,
) -> tuple[list[int], list[int], np.ndarray, np.ndarray, np.ndarray]:
    """Collect consistent observations from the SLAM map."""
    if not isinstance(slam_map, SLAMMap):
        raise ValueError("Expected a SLAMMap instance")

    observations = []
    used_keyframe_ids = set()
    used_map_point_ids = set()

    for map_point_id in sorted(slam_map.map_points):
        map_point = slam_map.map_points[map_point_id]

        if map_point.is_bad:
            continue

        for keyframe_id, keypoint_index in sorted(
            map_point.observations.items()
        ):
            if keyframe_id not in slam_map.keyframes:
                continue

            keyframe = slam_map.keyframes[keyframe_id]

            if keyframe.map_point_ids.get(keypoint_index) != map_point_id:
                continue

            if not 0 <= keypoint_index < len(keyframe.keypoints):
                continue

            observations.append(
                (
                    keyframe_id,
                    map_point_id,
                    keypoint_index,
                    keyframe.keypoints[keypoint_index],
                )
            )
            used_keyframe_ids.add(keyframe_id)
            used_map_point_ids.add(map_point_id)

    keyframe_ids = sorted(used_keyframe_ids)
    map_point_ids = sorted(used_map_point_ids)

    keyframe_indices = {
        keyframe_id: index
        for index, keyframe_id in enumerate(keyframe_ids)
    }
    map_point_indices = {
        map_point_id: index
        for index, map_point_id in enumerate(map_point_ids)
    }

    observation_keyframe_indices = np.asarray(
        [keyframe_indices[item[0]] for item in observations],
        dtype=np.int64,
    )
    observation_map_point_indices = np.asarray(
        [map_point_indices[item[1]] for item in observations],
        dtype=np.int64,
    )
    points_2d = np.asarray(
        [item[3] for item in observations],
        dtype=np.float64,
    ).reshape(-1, 2)

    return (
        keyframe_ids,
        map_point_ids,
        observation_keyframe_indices,
        observation_map_point_indices,
        points_2d,
    )


def _reprojection_residuals(
    poses: np.ndarray,
    points_3d: np.ndarray,
    observation_keyframe_indices: np.ndarray,
    observation_map_point_indices: np.ndarray,
    observed_points_2d: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray:
    """Calculate pixel reprojection residuals for all observations."""
    poses = np.asarray(poses, dtype=np.float64)
    points_3d = np.asarray(points_3d, dtype=np.float64)
    keyframe_indices = np.asarray(
        observation_keyframe_indices,
        dtype=np.int64,
    )
    map_point_indices = np.asarray(
        observation_map_point_indices,
        dtype=np.int64,
    )
    observed_points_2d = np.asarray(
        observed_points_2d,
        dtype=np.float64,
    )
    camera_matrix = _validate_camera_matrix(camera_matrix)

    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError("Poses must have shape (N, 4, 4)")

    if points_3d.ndim != 2 or points_3d.shape[1] != 3:
        raise ValueError("3D points must have shape (N, 3)")

    if (
        keyframe_indices.ndim != 1
        or map_point_indices.ndim != 1
        or len(keyframe_indices) != len(map_point_indices)
    ):
        raise ValueError("Observation indices must be matching 1D arrays")

    if (
        observed_points_2d.ndim != 2
        or observed_points_2d.shape != (len(keyframe_indices), 2)
    ):
        raise ValueError("Observed points must have shape (N, 2)")

    if (
        not np.isfinite(poses).all()
        or not np.isfinite(points_3d).all()
        or not np.isfinite(observed_points_2d).all()
    ):
        raise ValueError("Input arrays must contain finite values")

    if (
        np.any(keyframe_indices < 0)
        or np.any(keyframe_indices >= len(poses))
        or np.any(map_point_indices < 0)
        or np.any(map_point_indices >= len(points_3d))
    ):
        raise ValueError("Observation index is out of bounds")

    if not np.allclose(poses[:, 3, :], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("Poses must be homogeneous transformations")

    if len(keyframe_indices) == 0:
        return np.empty(0, dtype=np.float64)

    selected_poses = poses[keyframe_indices]
    selected_points = points_3d[map_point_indices]

    camera_points = np.einsum(
        "nij,nj->ni",
        selected_poses[:, :3, :3].transpose(0, 2, 1),
        selected_points - selected_poses[:, :3, 3],
    )

    if np.any(camera_points[:, 2] <= 1e-10):
        raise ValueError("Observed 3D points must be in front of the camera")

    projected_homogeneous = (
        camera_matrix @ camera_points.T
    ).T

    projected_points = (
        projected_homogeneous[:, :2]
        / projected_homogeneous[:, 2:3]
    )

    residuals = projected_points - observed_points_2d
    return residuals.reshape(-1)


def _optimization_residuals(
    parameters: np.ndarray,
    initial_poses: np.ndarray,
    baseline: float,
    initial_direction_angles: np.ndarray,
    points_shape: tuple[int, int],
    observation_keyframe_indices: np.ndarray,
    observation_map_point_indices: np.ndarray,
    observed_points_2d: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray:
    """Calculate residuals for the least-squares optimizer."""
    keyframe_count = len(initial_poses)
    poses = initial_poses.copy()
    cursor = 0

    # The first camera pose is fixed.
    for index in range(1, keyframe_count):
        rotation = Rotation.from_rotvec(
            parameters[cursor:cursor + 3]
        ).as_matrix()
        cursor += 3

        if index == 1:
            theta, phi = parameters[cursor:cursor + 2]
            cursor += 2

            direction = np.array(
                [
                    np.sin(theta) * np.cos(phi),
                    np.sin(theta) * np.sin(phi),
                    np.cos(theta),
                ]
            )
            center = initial_poses[0, :3, 3] + baseline * direction
        else:
            center = parameters[cursor:cursor + 3]
            cursor += 3

        poses[index, :3, :3] = rotation
        poses[index, :3, 3] = center

    points_3d = parameters[cursor:].reshape(points_shape)

    selected_poses = poses[observation_keyframe_indices]
    selected_points = points_3d[observation_map_point_indices]

    camera_points = np.einsum(
        "nij,nj->ni",
        selected_poses[:, :3, :3].transpose(0, 2, 1),
        selected_points - selected_poses[:, :3, 3],
    )

    # Keep residuals finite if a trial step moves a point behind a camera.
    depths = camera_points[:, 2]
    safe_depths = np.maximum(depths, 1e-6)

    projected_homogeneous = (
        camera_matrix @ camera_points.T
    ).T
    projected_points = (
        projected_homogeneous[:, :2] / safe_depths[:, None]
    )

    residuals = projected_points - observed_points_2d
    return residuals.reshape(-1)


def optimize_slam_map(
    slam_map: SLAMMap,
    camera_matrix: np.ndarray,
    *,
    max_nfev: int = 100,
    loss: str = "soft_l1",
    f_scale: float = 1.0,
) -> SLAMOptimizationResult:
    """Optimize camera poses and 3D points using Bundle Adjustment."""
    if not isinstance(slam_map, SLAMMap):
        raise ValueError("Expected a SLAMMap instance")

    camera_matrix = _validate_camera_matrix(camera_matrix)

    if (
        not isinstance(max_nfev, int)
        or isinstance(max_nfev, bool)
        or max_nfev <= 0
    ):
        raise ValueError("max_nfev must be a positive integer")

    if loss not in {"linear", "soft_l1", "huber", "cauchy", "arctan"}:
        raise ValueError("Unsupported optimization loss")

    if (
        not isinstance(f_scale, (int, float))
        or isinstance(f_scale, bool)
        or not np.isfinite(f_scale)
        or f_scale <= 0
    ):
        raise ValueError("f_scale must be a positive finite number")

    (
        keyframe_ids,
        map_point_ids,
        observation_keyframe_indices,
        observation_map_point_indices,
        observed_points_2d,
    ) = _collect_observations(slam_map)

    keyframe_count = len(keyframe_ids)
    point_count = len(map_point_ids)
    observation_count = len(observed_points_2d)

    if keyframe_count < 2:
        raise ValueError("At least two observed keyframes are required")

    if point_count < 3 or observation_count < 6:
        raise ValueError("At least three points and six observations are required")

    initial_poses = np.asarray(
        [slam_map.keyframes[keyframe_id].pose for keyframe_id in keyframe_ids],
        dtype=np.float64,
    ).copy()

    for pose in initial_poses:
        rotation = pose[:3, :3]
        if (
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
        ):
            raise ValueError("Keyframe rotations must be valid rotation matrices")

    initial_points = np.asarray(
        [slam_map.map_points[point_id].position for point_id in map_point_ids],
        dtype=np.float64,
    ).copy()

    first_center = initial_poses[0, :3, 3]
    second_center = initial_poses[1, :3, 3]
    baseline_vector = second_center - first_center
    baseline = float(np.linalg.norm(baseline_vector))

    if baseline <= 1e-10:
        raise ValueError("The first two keyframes must have distinct centers")

    direction = baseline_vector / baseline
    theta = float(np.arccos(np.clip(direction[2], -1.0, 1.0)))
    phi = float(np.arctan2(direction[1], direction[0]))

    initial_parameters = []

    for index in range(1, keyframe_count):
        pose = initial_poses[index]
        initial_parameters.extend(
            Rotation.from_matrix(pose[:3, :3]).as_rotvec()
        )

        if index == 1:
            initial_parameters.extend([theta, phi])
        else:
            initial_parameters.extend(pose[:3, 3])

    initial_parameters.extend(initial_points.ravel())
    initial_parameters = np.asarray(initial_parameters, dtype=np.float64)

    def residual_function(parameters):
        return _optimization_residuals(
            parameters,
            initial_poses,
            baseline,
            np.array([theta, phi]),
            initial_points.shape,
            observation_keyframe_indices,
            observation_map_point_indices,
            observed_points_2d,
            camera_matrix,
        )

    initial_residuals = residual_function(initial_parameters)
    initial_rmse = float(np.sqrt(np.mean(initial_residuals**2)))

    try:
        result = least_squares(
            residual_function,
            initial_parameters,
            method="trf",
            loss=loss,
            f_scale=float(f_scale),
            max_nfev=max_nfev,
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return SLAMOptimizationResult(
            success=False,
            initial_rmse=initial_rmse,
            final_rmse=initial_rmse,
            num_keyframes=keyframe_count,
            num_map_points=point_count,
            num_observations=observation_count,
            message=str(error),
        )

    final_residuals = residual_function(result.x)
    final_rmse = float(np.sqrt(np.mean(final_residuals**2)))

    if (
        not result.success
        or not np.isfinite(final_rmse)
        or final_rmse > initial_rmse + 1e-9
    ):
        return SLAMOptimizationResult(
            success=False,
            initial_rmse=initial_rmse,
            final_rmse=final_rmse,
            num_keyframes=keyframe_count,
            num_map_points=point_count,
            num_observations=observation_count,
            message=str(result.message),
        )

    optimized_poses = initial_poses.copy()
    cursor = 0

    for index in range(1, keyframe_count):
        optimized_poses[index, :3, :3] = Rotation.from_rotvec(
            result.x[cursor:cursor + 3]
        ).as_matrix()
        cursor += 3

        if index == 1:
            optimized_theta, optimized_phi = result.x[cursor:cursor + 2]
            cursor += 2
            direction = np.array(
                [
                    np.sin(optimized_theta) * np.cos(optimized_phi),
                    np.sin(optimized_theta) * np.sin(optimized_phi),
                    np.cos(optimized_theta),
                ]
            )
            optimized_poses[index, :3, 3] = (
                first_center + baseline * direction
            )
        else:
            optimized_poses[index, :3, 3] = result.x[cursor:cursor + 3]
            cursor += 3

    optimized_points = result.x[cursor:].reshape(initial_points.shape)

    # Update the map only after a successful optimization.
    for index, keyframe_id in enumerate(keyframe_ids):
        slam_map.keyframes[keyframe_id].pose = optimized_poses[index].copy()

    for index, map_point_id in enumerate(map_point_ids):
        slam_map.map_points[map_point_id].position = (
            optimized_points[index].copy()
        )

    return SLAMOptimizationResult(
        success=True,
        initial_rmse=initial_rmse,
        final_rmse=final_rmse,
        num_keyframes=keyframe_count,
        num_map_points=point_count,
        num_observations=observation_count,
        message=str(result.message),
    )