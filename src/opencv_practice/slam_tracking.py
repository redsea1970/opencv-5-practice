

"""PnP-based camera tracking for monocular SLAM."""

from dataclasses import dataclass

import cv2
import numpy as np

from opencv_practice.feature_utils import (
    detect_orb_features,
    match_orb_features,
)
from opencv_practice.slam_utils import SLAMMap
from opencv_practice.visual_odometry import _validate_camera_matrix


@dataclass
class SLAMTrackingResult:
    """Result of tracking a camera frame against a SLAM map."""

    success: bool
    pose: np.ndarray | None
    num_matches: int
    num_inliers: int


def _has_spatially_distributed_inliers(
    image_points: np.ndarray,
    inlier_indices: np.ndarray,
    image_shape: tuple[int, ...],
) -> bool:
    """Check whether inliers provide sufficient image-space coverage."""

    height, width = image_shape[:2]

    if height <= 0 or width <= 0:
        return False

    points = image_points[inlier_indices]

    if len(points) < 4:
        return False

    x_span = np.ptp(points[:, 0]) / width
    y_span = np.ptp(points[:, 1]) / height

    if x_span < 0.20 or y_span < 0.20:
        return False

    columns = np.clip(
        (points[:, 0] / width * 4).astype(int), 0, 3
    )
    rows = np.clip(
        (points[:, 1] / height * 3).astype(int), 0, 2
    )

    occupied_cells = len(set(zip(columns, rows)))

    return occupied_cells >= 4


def track_frame(
    image: np.ndarray,
    slam_map: SLAMMap,
    camera_matrix: np.ndarray,
    n_features: int = 1000,
    max_distance: float = 60.0,
    min_inliers: int = 6,
    reprojection_error: float = 8.0,
    confidence: float = 0.99,
    iterations_count: int = 100,
) -> SLAMTrackingResult:
    """Estimate the camera pose by matching map points and solving PnP."""

    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError("Image must be a non-empty BGR image")

    if not isinstance(slam_map, SLAMMap):
        raise ValueError("slam_map must be an SLAMMap instance")

    camera_matrix = _validate_camera_matrix(camera_matrix)

    if (
        isinstance(n_features, bool)
        or not isinstance(n_features, int)
        or n_features <= 0
    ):
        raise ValueError("n_features must be a positive integer")

    if (
        isinstance(min_inliers, bool)
        or not isinstance(min_inliers, int)
        or min_inliers < 4
    ):
        raise ValueError("min_inliers must be an integer of at least 4")

    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be positive and finite")

    if not np.isfinite(reprojection_error) or reprojection_error <= 0:
        raise ValueError("reprojection_error must be positive and finite")

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    if (
        isinstance(iterations_count, bool)
        or not isinstance(iterations_count, int)
        or iterations_count <= 0
    ):
        raise ValueError("iterations_count must be a positive integer")

    map_points = [
        point
        for _, point in sorted(slam_map.map_points.items())
        if not point.is_bad
    ]

    if len(map_points) < 4:
        return SLAMTrackingResult(False, None, 0, 0)

    keypoints, frame_descriptors = detect_orb_features(
        image, n_features
    )

    if (
        not keypoints
        or frame_descriptors is None
        or len(frame_descriptors) == 0
    ):
        return SLAMTrackingResult(False, None, 0, 0)

    map_descriptors = np.asarray(
        [point.descriptor for point in map_points],
        dtype=np.uint8,
    )

    matches = match_orb_features(
        map_descriptors,
        frame_descriptors,
        max_distance=max_distance,
    )

    if len(matches) < 4:
        return SLAMTrackingResult(False, None, len(matches), 0)

    object_points = []
    image_points = []

    for match in matches:
        map_index = match.queryIdx
        frame_index = match.trainIdx

        if map_index >= len(map_points) or frame_index >= len(keypoints):
            continue

        object_points.append(map_points[map_index].position)
        image_points.append(keypoints[frame_index].pt)

    if len(object_points) < 4:
        return SLAMTrackingResult(False, None, len(object_points), 0)

    object_points = np.asarray(object_points, dtype=np.float64)
    image_points = np.asarray(image_points, dtype=np.float64)

    success, rotation_vector, translation_vector, inliers = (
        cv2.solvePnPRansac(
            object_points,
            image_points,
            camera_matrix,
            None,
            iterationsCount=iterations_count,
            reprojectionError=reprojection_error,
            confidence=confidence,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    )

    num_inliers = 0 if inliers is None else len(inliers)

    if (
        not success
        or rotation_vector is None
        or translation_vector is None
        or num_inliers < min_inliers
    ):
        return SLAMTrackingResult(
            False, None, len(object_points), num_inliers
        )

    inlier_indices = np.asarray(inliers, dtype=np.int64).reshape(-1)

    if (
        np.any(inlier_indices < 0)
        or np.any(inlier_indices >= len(image_points))
    ):
        return SLAMTrackingResult(
            False, None, len(object_points), num_inliers
        )

    inlier_ratio = num_inliers / len(object_points)

    if inlier_ratio < 0.30:
        return SLAMTrackingResult(
            False, None, len(object_points), num_inliers
        )

    if not _has_spatially_distributed_inliers(
        image_points, inlier_indices, image.shape
    ):
        return SLAMTrackingResult(
            False, None, len(object_points), num_inliers
        )

    rotation_world_to_camera, _ = cv2.Rodrigues(rotation_vector)

    rotation_camera_to_world = rotation_world_to_camera.T
    translation_camera_to_world = (
        -rotation_camera_to_world @ translation_vector.reshape(3)
    )

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation_camera_to_world
    pose[:3, 3] = translation_camera_to_world

    return SLAMTrackingResult(
        True, pose, len(object_points), num_inliers
    )
