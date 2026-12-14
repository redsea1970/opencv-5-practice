
"""Loop closure candidate detection for a monocular SLAM map."""

from dataclasses import dataclass

import cv2
import numpy as np

from opencv_practice.feature_utils import match_orb_features_knn
from opencv_practice.slam_utils import KeyFrame, SLAMMap
from opencv_practice.visual_odometry import _validate_camera_matrix


@dataclass
class LoopCandidate:
    """A previous keyframe that may represent a revisited place."""

    keyframe_id: int
    matches: list[cv2.DMatch]

    @property
    def match_count(self) -> int:
        """Return the number of descriptor matches."""
        return len(self.matches)

    @property
    def mean_distance(self) -> float:
        """Return the average Hamming distance of matched descriptors."""
        if not self.matches:
            return 0.0

        return float(np.mean([match.distance for match in self.matches]))


def detect_loop_candidates(
    current_keyframe: KeyFrame,
    slam_map: SLAMMap,
    min_keyframe_gap: int = 10,
    min_matches: int = 20,
    ratio: float = 0.75,
    max_candidates: int = 5,
) -> list[LoopCandidate]:
    """Find visually similar keyframes outside the recent local history."""
    if not isinstance(current_keyframe, KeyFrame):
        raise ValueError("Expected a KeyFrame instance")

    if not isinstance(slam_map, SLAMMap):
        raise ValueError("Expected a SLAMMap instance")

    if (
        not isinstance(min_keyframe_gap, int)
        or isinstance(min_keyframe_gap, bool)
        or min_keyframe_gap < 1
    ):
        raise ValueError("Minimum keyframe gap must be a positive integer")

    if (
        not isinstance(min_matches, int)
        or isinstance(min_matches, bool)
        or min_matches < 1
    ):
        raise ValueError("Minimum matches must be a positive integer")

    if (
        not isinstance(max_candidates, int)
        or isinstance(max_candidates, bool)
        or max_candidates < 1
    ):
        raise ValueError("Maximum candidates must be a positive integer")

    if (
        not isinstance(ratio, (int, float))
        or isinstance(ratio, bool)
        or not np.isfinite(ratio)
        or not 0 < ratio < 1
    ):
        raise ValueError("Ratio must be a number between 0 and 1")

    candidates = []

    for keyframe_id, keyframe in slam_map.keyframes.items():
        if keyframe_id >= current_keyframe.id:
            continue

        if current_keyframe.id - keyframe_id < min_keyframe_gap:
            continue

        matches = match_orb_features_knn(
            current_keyframe.descriptors,
            keyframe.descriptors,
            ratio=ratio,
        )

        if len(matches) < min_matches:
            continue

        candidates.append(
            LoopCandidate(
                keyframe_id=keyframe_id,
                matches=matches,
            )
        )

    candidates.sort(
        key=lambda candidate: (
            -candidate.match_count,
            candidate.mean_distance,
            candidate.keyframe_id,
        )
    )

    return candidates[:max_candidates]
@dataclass
class LoopVerificationResult:
    """Geometric verification result for a loop closure candidate."""

    keyframe_id: int
    success: bool
    pose: np.ndarray | None
    num_matches: int
    num_inliers: int
    inlier_ratio: float


def verify_loop_candidate(
    current_keyframe: KeyFrame,
    candidate: LoopCandidate,
    slam_map: SLAMMap,
    camera_matrix: np.ndarray,
    min_inliers: int = 6,
    reprojection_error: float = 4.0,
    confidence: float = 0.99,
    iterations_count: int = 200,
) -> LoopVerificationResult:
    """Verify a loop candidate using 3D-to-2D PnP correspondences."""

    if not isinstance(current_keyframe, KeyFrame):
        raise ValueError("Expected a KeyFrame instance")

    if not isinstance(candidate, LoopCandidate):
        raise ValueError("Expected a LoopCandidate instance")

    if not isinstance(slam_map, SLAMMap):
        raise ValueError("Expected a SLAMMap instance")

    if candidate.keyframe_id not in slam_map.keyframes:
        raise ValueError("Candidate keyframe is missing from the SLAM map")

    camera_matrix = _validate_camera_matrix(camera_matrix)

    if (
        isinstance(min_inliers, bool)
        or not isinstance(min_inliers, int)
        or min_inliers < 4
    ):
        raise ValueError("min_inliers must be an integer of at least 4")

    if (
        isinstance(reprojection_error, bool)
        or not isinstance(reprojection_error, (int, float))
        or not np.isfinite(reprojection_error)
        or reprojection_error <= 0
    ):
        raise ValueError("reprojection_error must be positive and finite")

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not np.isfinite(confidence)
        or not 0 < confidence < 1
    ):
        raise ValueError("confidence must be between 0 and 1")

    if (
        isinstance(iterations_count, bool)
        or not isinstance(iterations_count, int)
        or iterations_count <= 0
    ):
        raise ValueError("iterations_count must be a positive integer")

    candidate_keyframe = slam_map.keyframes[candidate.keyframe_id]

    object_points = []
    image_points = []

    for match in candidate.matches:
        current_index = match.queryIdx
        candidate_index = match.trainIdx

        if (
            current_index >= len(current_keyframe.keypoints)
            or candidate_index >= len(candidate_keyframe.keypoints)
        ):
            continue

        map_point_id = candidate_keyframe.map_point_ids.get(
            candidate_index
        )

        if map_point_id is None:
            continue

        map_point = slam_map.map_points.get(map_point_id)

        if map_point is None or map_point.is_bad:
            continue

        object_points.append(map_point.position)
        image_points.append(
            current_keyframe.keypoints[current_index]
        )

    num_matches = len(object_points)

    if num_matches < 4:
        return LoopVerificationResult(
            candidate.keyframe_id,
            False,
            None,
            num_matches,
            0,
            0.0,
        )

    object_points = np.asarray(object_points, dtype=np.float64)
    image_points = np.asarray(image_points, dtype=np.float64)

    success, rotation_vector, translation_vector, inliers = (
        cv2.solvePnPRansac(
            object_points,
            image_points,
            camera_matrix,
            None,
            iterationsCount=iterations_count,
            reprojectionError=float(reprojection_error),
            confidence=float(confidence),
            flags=cv2.SOLVEPNP_EPNP,
        )
    )

    num_inliers = 0 if inliers is None else len(inliers)
    inlier_ratio = num_inliers / num_matches

    if (
        not success
        or rotation_vector is None
        or translation_vector is None
        or num_inliers < min_inliers
    ):
        return LoopVerificationResult(
            candidate.keyframe_id,
            False,
            None,
            num_matches,
            num_inliers,
            inlier_ratio,
        )

    rotation_world_to_camera, _ = cv2.Rodrigues(rotation_vector)

    rotation_camera_to_world = rotation_world_to_camera.T
    translation_camera_to_world = (
        -rotation_camera_to_world @ translation_vector.reshape(3)
    )

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation_camera_to_world
    pose[:3, 3] = translation_camera_to_world

    return LoopVerificationResult(
        candidate.keyframe_id,
        True,
        pose,
        num_matches,
        num_inliers,
        inlier_ratio,
    )
