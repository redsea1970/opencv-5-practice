"""Monocular SLAM map initialization."""

import cv2
import numpy as np

from opencv_practice.slam_utils import KeyFrame, MapPoint, SLAMMap
from opencv_practice.visual_odometry import (
    CameraMotion,
    _validate_camera_matrix,
)


def initialize_slam_map(
    motion: CameraMotion,
    camera_matrix: np.ndarray,
    timestamp1: float = 0.0,
    timestamp2: float = 1.0,
    *,
    min_map_points: int = 2,
    min_triangulation_angle: float = 1.0,
    max_reprojection_error: float = 4.0,
) -> SLAMMap | None:
    """Initialize a monocular SLAM map from two camera frames."""
    if not isinstance(motion, CameraMotion):
        raise ValueError("Motion must be a CameraMotion instance")

    camera_matrix = _validate_camera_matrix(camera_matrix)

    for timestamp, name in (
        (timestamp1, "Timestamp1"),
        (timestamp2, "Timestamp2"),
    ):
        if (
            not isinstance(timestamp, (int, float))
            or isinstance(timestamp, bool)
            or not np.isfinite(timestamp)
            or timestamp < 0
        ):
            raise ValueError(f"{name} must be a non-negative number")

    if timestamp2 <= timestamp1:
        raise ValueError("Timestamp2 must be greater than timestamp1")

    if (
        not isinstance(min_map_points, int)
        or isinstance(min_map_points, bool)
        or min_map_points < 2
    ):
        raise ValueError("min_map_points must be an integer >= 2")

    if (
        not isinstance(min_triangulation_angle, (int, float))
        or isinstance(min_triangulation_angle, bool)
        or not np.isfinite(min_triangulation_angle)
        or not 0.0 <= min_triangulation_angle < 180.0
    ):
        raise ValueError(
            "min_triangulation_angle must be between 0 and 180 degrees"
        )

    if (
        not isinstance(max_reprojection_error, (int, float))
        or isinstance(max_reprojection_error, bool)
        or not np.isfinite(max_reprojection_error)
        or max_reprojection_error <= 0.0
    ):
        raise ValueError("max_reprojection_error must be positive and finite")

    rotation = np.asarray(motion.rotation, dtype=np.float64)
    translation = np.asarray(motion.translation, dtype=np.float64)

    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("Rotation must be a finite 3x3 matrix")

    if translation.size != 3 or not np.isfinite(translation).all():
        raise ValueError("Translation must contain three finite values")

    translation = translation.reshape(3, 1)

    points1 = np.asarray(motion.points1, dtype=np.float64)
    points2 = np.asarray(motion.points2, dtype=np.float64)

    if (
        points1.ndim != 2
        or points1.shape[1] != 2
        or points2.shape != points1.shape
        or not np.isfinite(points1).all()
        or not np.isfinite(points2).all()
    ):
        raise ValueError("Motion points must have matching shape (N, 2)")

    descriptors1 = motion.descriptors1
    descriptors2 = motion.descriptors2

    if (
        not isinstance(descriptors1, np.ndarray)
        or not isinstance(descriptors2, np.ndarray)
        or descriptors1.dtype != np.uint8
        or descriptors2.dtype != np.uint8
        or descriptors1.ndim != 2
        or descriptors2.ndim != 2
        or descriptors1.shape[1:] != (32,)
        or descriptors2.shape[1:] != (32,)
        or len(descriptors1) != len(points1)
        or len(descriptors2) != len(points2)
    ):
        raise ValueError(
            "Motion descriptors must match points and have shape (N, 32)"
        )

    if len(points1) < min_map_points:
        return None

    projection1 = camera_matrix @ np.hstack(
        (np.eye(3), np.zeros((3, 1)))
    )
    projection2 = camera_matrix @ np.hstack(
        (rotation, translation)
    )

    homogeneous_points = cv2.triangulatePoints(
        projection1,
        projection2,
        points1.T,
        points2.T,
    )

    valid_w = (
        np.isfinite(homogeneous_points).all(axis=0)
        & (np.abs(homogeneous_points[3]) > 1e-10)
    )
    if not np.any(valid_w):
        return None

    points_3d = np.full((len(points1), 3), np.nan)
    points_3d[valid_w] = (
        homogeneous_points[:3, valid_w]
        / homogeneous_points[3, valid_w]
    ).T

    valid_w_indices = np.flatnonzero(valid_w)
    points_camera2 = (
        rotation @ points_3d[valid_w_indices].T + translation
    ).T

    positive_depth = (
        (points_3d[valid_w_indices, 2] > 0)
        & (points_camera2[:, 2] > 0)
    )
    finite_points = np.isfinite(points_3d[valid_w_indices]).all(axis=1)
    valid_local_indices = np.flatnonzero(positive_depth & finite_points)

    if len(valid_local_indices) == 0:
        return None

    valid_indices = valid_w_indices[valid_local_indices]
    points_camera2_valid = points_camera2[valid_local_indices]

    # Calculate triangulation angles between the two viewing rays.
    rays1 = points_3d[valid_indices]
    rays2 = (rotation.T @ points_camera2_valid.T).T

    norms1 = np.linalg.norm(rays1, axis=1)
    norms2 = np.linalg.norm(rays2, axis=1)
    cosine = np.sum(rays1 * rays2, axis=1) / (norms1 * norms2)
    cosine = np.clip(cosine, -1.0, 1.0)
    angles = np.degrees(np.arccos(cosine))

    # Reproject the 3D points into both camera frames.
    projected1_h = (camera_matrix @ rays1.T).T
    projected2_h = (camera_matrix @ points_camera2_valid.T).T

    projected1 = projected1_h[:, :2] / projected1_h[:, 2:3]
    projected2 = projected2_h[:, :2] / projected2_h[:, 2:3]

    errors1 = np.linalg.norm(projected1 - points1[valid_indices], axis=1)
    errors2 = np.linalg.norm(projected2 - points2[valid_indices], axis=1)

    valid_geometry = (
        (angles >= min_triangulation_angle)
        & np.isfinite(errors1)
        & np.isfinite(errors2)
        & (errors1 <= max_reprojection_error)
        & (errors2 <= max_reprojection_error)
    )
    valid_indices = valid_indices[valid_geometry]

    if len(valid_indices) < min_map_points:
        return None

    second_pose = np.eye(4)
    second_pose[:3, :3] = rotation.T
    second_pose[:3, 3] = -rotation.T @ translation.reshape(3)

    keyframe1 = KeyFrame(
        id=0,
        timestamp=float(timestamp1),
        pose=np.eye(4),
        keypoints=points1,
        descriptors=descriptors1,
    )

    keyframe2 = KeyFrame(
        id=1,
        timestamp=float(timestamp2),
        pose=second_pose,
        keypoints=points2,
        descriptors=descriptors2,
    )

    slam_map = SLAMMap()
    slam_map.add_keyframe(keyframe1)
    slam_map.add_keyframe(keyframe2)

    for map_point_id, index in enumerate(valid_indices):
        map_point = MapPoint(
            id=map_point_id,
            position=points_3d[index],
            descriptor=descriptors1[index],
        )
        slam_map.add_map_point(map_point)
        slam_map.add_observation(0, map_point_id, int(index))
        slam_map.add_observation(1, map_point_id, int(index))

    return slam_map
