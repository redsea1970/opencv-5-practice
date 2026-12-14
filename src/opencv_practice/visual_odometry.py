
"""Monocular visual odometry utilities."""

from dataclasses import dataclass

import cv2
import numpy as np

from opencv_practice.feature_utils import (
    detect_orb_features,
    match_orb_features_knn,
)


@dataclass
class CameraMotion:
    """Estimated relative camera motion between two frames."""

    rotation: np.ndarray
    translation: np.ndarray
    essential_matrix: np.ndarray
    num_matches: int
    num_inliers: int
    points1: np.ndarray
    points2: np.ndarray
    descriptors1: np.ndarray
    descriptors2: np.ndarray


def _validate_points(
    points1: np.ndarray,
    points2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate corresponding 2D image points."""
    for points, name in (
        (points1, "Points1"),
        (points2, "Points2"),
    ):
        if not isinstance(points, np.ndarray):
            raise ValueError(f"{name} must be a NumPy array")

        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"{name} must have shape (N, 2)")

        if points.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain numeric values")

        if not np.isfinite(points).all():
            raise ValueError(f"{name} must contain finite values")

    if len(points1) != len(points2):
        raise ValueError("Point arrays must have the same length")

    return (
        np.ascontiguousarray(points1, dtype=np.float64),
        np.ascontiguousarray(points2, dtype=np.float64),
    )


def _validate_camera_matrix(camera_matrix: np.ndarray) -> np.ndarray:
    """Validate the camera intrinsic matrix."""
    if not isinstance(camera_matrix, np.ndarray):
        raise ValueError("Camera matrix must be a NumPy array")

    if camera_matrix.shape != (3, 3):
        raise ValueError("Camera matrix must have shape (3, 3)")

    if camera_matrix.dtype.kind not in "iuf":
        raise ValueError("Camera matrix must contain numeric values")

    if not np.isfinite(camera_matrix).all():
        raise ValueError("Camera matrix must contain finite values")

    if camera_matrix[0, 0] <= 0 or camera_matrix[1, 1] <= 0:
        raise ValueError("Camera focal lengths must be positive")

    return np.ascontiguousarray(camera_matrix, dtype=np.float64)


def estimate_essential_matrix(
    points1: np.ndarray,
    points2: np.ndarray,
    camera_matrix: np.ndarray,
    ransac_threshold: float = 1.0,
    confidence: float = 0.999,
    max_iterations: int = 1000,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Estimate the essential matrix from corresponding image points."""
    points1, points2 = _validate_points(points1, points2)
    camera_matrix = _validate_camera_matrix(camera_matrix)

    if (
        not isinstance(ransac_threshold, (int, float))
        or isinstance(ransac_threshold, bool)
        or not np.isfinite(ransac_threshold)
        or ransac_threshold <= 0
    ):
        raise ValueError("RANSAC threshold must be a positive number")

    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not np.isfinite(confidence)
        or not 0 < confidence < 1
    ):
        raise ValueError("Confidence must be between 0 and 1")

    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations <= 0
    ):
        raise ValueError("Maximum iterations must be a positive integer")

    if len(points1) < 5:
        return None, None

    essential_matrix, mask = cv2.findEssentialMat(
        points1,
        points2,
        camera_matrix,
        method=cv2.RANSAC,
        prob=confidence,
        threshold=ransac_threshold,
        maxIters=max_iterations,
    )

    return essential_matrix, mask


def recover_camera_pose(
    essential_matrix: np.ndarray,
    points1: np.ndarray,
    points2: np.ndarray,
    camera_matrix: np.ndarray,
    inlier_mask: np.ndarray | None = None,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Recover relative camera rotation and translation direction."""
    if not isinstance(essential_matrix, np.ndarray):
        raise ValueError("Essential matrix must be a NumPy array")

    if essential_matrix.shape != (3, 3):
        raise ValueError("Essential matrix must have shape (3, 3)")

    if essential_matrix.dtype.kind not in "iuf":
        raise ValueError("Essential matrix must contain numeric values")

    if not np.isfinite(essential_matrix).all():
        raise ValueError("Essential matrix must contain finite values")

    points1, points2 = _validate_points(points1, points2)
    camera_matrix = _validate_camera_matrix(camera_matrix)

    if len(points1) < 5:
        raise ValueError("At least five point correspondences are required")

    if inlier_mask is not None:
        if not isinstance(inlier_mask, np.ndarray):
            raise ValueError("Inlier mask must be a NumPy array")

        if inlier_mask.shape not in ((len(points1),), (len(points1), 1)):
            raise ValueError("Inlier mask must match the number of points")

        if inlier_mask.dtype.kind not in "biuf":
            raise ValueError("Inlier mask must contain numeric values")

        if not np.isfinite(inlier_mask).all():
            raise ValueError("Inlier mask must contain finite values")

        inlier_mask = np.ascontiguousarray(
            inlier_mask.reshape(-1, 1),
            dtype=np.uint8,
        )

    return cv2.recoverPose(
        essential_matrix,
        points1,
        points2,
        camera_matrix,
        mask=inlier_mask,
    )


def estimate_frame_motion(
    frame1: np.ndarray,
    frame2: np.ndarray,
    camera_matrix: np.ndarray,
    n_features: int = 1000,
    ratio: float = 0.75,
    ransac_threshold: float = 1.0,
    confidence: float = 0.999,
    max_iterations: int = 1000,
) -> CameraMotion | None:
    """Estimate relative camera motion between two BGR frames."""
    for frame, name in ((frame1, "Frame1"), (frame2, "Frame2")):
        if not isinstance(frame, np.ndarray):
            raise ValueError(f"{name} must be a NumPy array")

        if frame.size == 0:
            raise ValueError(f"{name} must not be empty")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"{name} must have 3 color channels")

        if frame.dtype != np.uint8:
            raise ValueError(f"{name} must have uint8 dtype")

    if frame1.shape != frame2.shape:
        raise ValueError("Frames must have the same dimensions")

    camera_matrix = _validate_camera_matrix(camera_matrix)

    keypoints1, descriptors1 = detect_orb_features(
        frame1,
        n_features=n_features,
    )
    keypoints2, descriptors2 = detect_orb_features(
        frame2,
        n_features=n_features,
    )

    matches = match_orb_features_knn(
        descriptors1,
        descriptors2,
        ratio=ratio,
    )

    if len(matches) < 5:
        return None

    points1 = np.float64(
        [keypoints1[match.queryIdx].pt for match in matches]
    )
    points2 = np.float64(
        [keypoints2[match.trainIdx].pt for match in matches]
    )

    essential_matrix, mask = estimate_essential_matrix(
        points1,
        points2,
        camera_matrix,
        ransac_threshold=ransac_threshold,
        confidence=confidence,
        max_iterations=max_iterations,
    )

    if essential_matrix is None:
        return None

    if essential_matrix.ndim != 2 or essential_matrix.shape[1] != 3:
        return None

    if essential_matrix.shape[0] % 3 != 0:
        return None

    # OpenCV may return several stacked 3x3 solutions.
    essential_matrix = essential_matrix[:3, :]

    if mask is not None and mask.shape not in (
        (len(matches),),
        (len(matches), 1),
    ):
        return None

    num_inliers, rotation, translation, pose_mask = recover_camera_pose(
        essential_matrix,
        points1,
        points2,
        camera_matrix,
        inlier_mask=mask,
    )

    if num_inliers <= 0:
        return None
    pose_inliers = pose_mask.reshape(-1).astype(bool)

    if len(pose_inliers) != len(matches):
        return None

    inlier_matches = [
        match
        for match, is_inlier in zip(matches, pose_inliers)
        if is_inlier
    ]

    points1 = points1[pose_inliers]
    points2 = points2[pose_inliers]

    matched_descriptors1 = descriptors1[
        [match.queryIdx for match in inlier_matches]
    ]
    matched_descriptors2 = descriptors2[
        [match.trainIdx for match in inlier_matches]
    ]

    return CameraMotion(
        rotation=rotation,
        translation=translation,
        essential_matrix=essential_matrix,
        num_matches=len(matches),
        num_inliers=num_inliers,
        points1=points1,
        points2=points2,
        descriptors1=matched_descriptors1,
        descriptors2=matched_descriptors2,
    )
