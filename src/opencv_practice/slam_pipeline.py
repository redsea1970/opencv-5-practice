"""Integrated monocular SLAM pipeline."""

from dataclasses import dataclass

import cv2
import numpy as np

from opencv_practice.slam_initialization import initialize_slam_map
from opencv_practice.slam_loop_closure import (
    LoopVerificationResult,
    detect_loop_candidates,
    verify_loop_candidate,
)
from opencv_practice.slam_optimization import (
    SLAMOptimizationResult,
    optimize_slam_map,
)
from opencv_practice.slam_tracking import (
    SLAMTrackingResult,
    track_frame,
)
from opencv_practice.slam_utils import KeyFrame, MapPoint, SLAMMap
from opencv_practice.visual_odometry import (
    detect_orb_features,
    estimate_frame_motion,
    match_orb_features_knn,
)


@dataclass
class SLAMPipelineResult:
    """Result of processing one frame."""

    tracking: SLAMTrackingResult
    keyframe_added: bool = False
    num_new_map_points: int = 0
    loop_closure: LoopVerificationResult | None = None
    optimization: SLAMOptimizationResult | None = None


class SLAMPipeline:
    """Coordinate initialization, tracking, mapping and optimization."""

    def __init__(
        self,
        camera_matrix: np.ndarray,
        *,
        n_features: int = 1000,
        keyframe_interval: int = 5,
        min_keyframe_inliers: int = 12,
        min_initial_map_points: int = 20,
        match_ratio: float = 0.75,
        max_reprojection_error: float = 4.0,
        min_triangulation_angle: float = 1.0,
        loop_closure_enabled: bool = True,
        loop_closure_interval: int = 5,
        optimization_interval: int = 5,
    ) -> None:
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64)

        if (
            self.camera_matrix.shape != (3, 3)
            or not np.isfinite(self.camera_matrix).all()
            or not np.allclose(
                self.camera_matrix[2], [0.0, 0.0, 1.0]
            )
            or self.camera_matrix[0, 0] <= 0
            or self.camera_matrix[1, 1] <= 0
        ):
            raise ValueError("Camera matrix must be a valid 3x3 matrix")

        integer_parameters = {
            "n_features": n_features,
            "keyframe_interval": keyframe_interval,
            "min_keyframe_inliers": min_keyframe_inliers,
            "min_initial_map_points": min_initial_map_points,
            "loop_closure_interval": loop_closure_interval,
            "optimization_interval": optimization_interval,
        }
        for name, value in integer_parameters.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if min_initial_map_points < 2:
            raise ValueError("min_initial_map_points must be an integer >= 2")

        if (
            isinstance(match_ratio, bool)
            or not np.isfinite(match_ratio)
            or not 0.0 < match_ratio < 1.0
        ):
            raise ValueError("match_ratio must be between 0 and 1")

        for name, value in (
            ("max_reprojection_error", max_reprojection_error),
            ("min_triangulation_angle", min_triangulation_angle),
        ):
            if (
                isinstance(value, bool)
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")

        if not isinstance(loop_closure_enabled, bool):
            raise ValueError("loop_closure_enabled must be boolean")

        self.n_features = n_features
        self.keyframe_interval = keyframe_interval
        self.min_keyframe_inliers = min_keyframe_inliers
        self.min_initial_map_points = min_initial_map_points
        self.match_ratio = float(match_ratio)
        self.max_reprojection_error = float(max_reprojection_error)
        self.min_triangulation_angle = float(min_triangulation_angle)
        self.loop_closure_enabled = loop_closure_enabled
        self.loop_closure_interval = loop_closure_interval
        self.optimization_interval = optimization_interval

        self.slam_map: SLAMMap | None = None
        self.frames_since_keyframe = 0
        self.processed_frames = 0

    @property
    def initialized(self) -> bool:
        """Return whether the pipeline has an initialized map."""
        return self.slam_map is not None

    def initialize(
        self,
        first_frame: np.ndarray,
        second_frame: np.ndarray,
        timestamp1: float = 0.0,
        timestamp2: float = 1.0,
    ) -> SLAMMap | None:
        """Initialize the map from the first two frames."""
        if self.initialized:
            raise RuntimeError("SLAM pipeline is already initialized")

        motion = estimate_frame_motion(
            first_frame,
            second_frame,
            self.camera_matrix,
            n_features=self.n_features,
        )
        if motion is None:
            return None

        slam_map = initialize_slam_map(
            motion,
            self.camera_matrix,
            timestamp1=timestamp1,
            timestamp2=timestamp2,
            min_map_points=self.min_initial_map_points,
            min_triangulation_angle=self.min_triangulation_angle,
            max_reprojection_error=self.max_reprojection_error,
        )
        if slam_map is not None:
            self.slam_map = slam_map
            self.frames_since_keyframe = 0
            self.processed_frames = 2

        return slam_map

    def process_frame(
        self,
        image: np.ndarray,
        timestamp: float,
    ) -> SLAMPipelineResult:
        """Track a frame and update the map when a keyframe is selected."""
        if self.slam_map is None:
            raise RuntimeError("Initialize the SLAM pipeline first")

        if (
            isinstance(timestamp, bool)
            or not np.isscalar(timestamp)
            or not np.isfinite(timestamp)
        ):
            raise ValueError("timestamp must be finite")

        last_keyframe = self._last_keyframe()
        if timestamp <= last_keyframe.timestamp:
            raise ValueError("timestamp must be newer than the last keyframe")

        tracking = track_frame(
            image,
            self.slam_map,
            self.camera_matrix,
            n_features=self.n_features,
        )
        self.processed_frames += 1
        self.frames_since_keyframe += 1

        if not tracking.success or tracking.pose is None:
            return SLAMPipelineResult(tracking=tracking)

        should_add_keyframe = (
            self.frames_since_keyframe >= self.keyframe_interval
            or tracking.num_inliers < self.min_keyframe_inliers
        )
        if not should_add_keyframe:
            return SLAMPipelineResult(tracking=tracking)

        keypoints, descriptors = detect_orb_features(
            image,
            n_features=self.n_features,
        )
        if descriptors is None or len(keypoints) == 0:
            return SLAMPipelineResult(tracking=tracking)

        points_2d = np.array(
            [[point.pt[0], point.pt[1]] for point in keypoints],
            dtype=np.float64,
        )
        keyframe_id = max(self.slam_map.keyframes, default=-1) + 1
        current = KeyFrame(
            id=keyframe_id,
            timestamp=float(timestamp),
            pose=tracking.pose.copy(),
            keypoints=points_2d,
            descriptors=descriptors.copy(),
        )
        self.slam_map.add_keyframe(current)
        self.frames_since_keyframe = 0

        loop_result = self._check_loop_closure(current)
        if loop_result is not None and loop_result.success:
            current.pose = loop_result.pose.copy()

        new_points = self._grow_map(self._last_previous_keyframe(current), current)

        optimization_result = None
        if len(self.slam_map.keyframes) % self.optimization_interval == 0:
            try:
                optimization_result = optimize_slam_map(
                    self.slam_map,
                    self.camera_matrix,
                )
            except ValueError:
                # The map may not yet contain enough observations for BA.
                optimization_result = None

        return SLAMPipelineResult(
            tracking=tracking,
            keyframe_added=True,
            num_new_map_points=new_points,
            loop_closure=loop_result,
            optimization=optimization_result,
        )

    def _last_keyframe(self) -> KeyFrame:
        """Return the newest keyframe."""
        assert self.slam_map is not None
        return max(
            self.slam_map.keyframes.values(),
            key=lambda keyframe: keyframe.timestamp,
        )

    def _last_previous_keyframe(self, current: KeyFrame) -> KeyFrame:
        """Return the newest keyframe preceding the current one."""
        assert self.slam_map is not None
        previous = [
            keyframe
            for keyframe in self.slam_map.keyframes.values()
            if keyframe.id != current.id
        ]
        return max(previous, key=lambda keyframe: keyframe.timestamp)

    def _check_loop_closure(
        self,
        current: KeyFrame,
    ) -> LoopVerificationResult | None:
        """Search for and geometrically verify a loop candidate."""
        assert self.slam_map is not None

        if (
            not self.loop_closure_enabled
            or current.id % self.loop_closure_interval != 0
        ):
            return None

        candidates = detect_loop_candidates(current, self.slam_map)
        for candidate in candidates:
            result = verify_loop_candidate(
                current,
                candidate,
                self.slam_map,
                self.camera_matrix,
            )
            if result.success:
                return result

        return None

    def _grow_map(
        self,
        previous: KeyFrame,
        current: KeyFrame,
    ) -> int:
        """Transfer existing observations and triangulate new map points."""
        assert self.slam_map is not None

        matches = match_orb_features_knn(
            previous.descriptors,
            current.descriptors,
            ratio=self.match_ratio,
        )
        if not matches:
            return 0

        used_current_indices: set[int] = set()
        triangulation_matches = []

        for match in matches:
            previous_index = match.queryIdx
            current_index = match.trainIdx

            if (
                previous_index >= len(previous.keypoints)
                or current_index >= len(current.keypoints)
                or current_index in used_current_indices
            ):
                continue

            used_current_indices.add(current_index)
            map_point_id = previous.map_point_ids.get(previous_index)

            if map_point_id is not None:
                map_point = self.slam_map.map_points.get(map_point_id)
                if map_point is not None and not map_point.is_bad:
                    self.slam_map.add_observation(
                        current.id,
                        map_point_id,
                        current_index,
                    )
                # An already-associated feature must not be triangulated again.
                continue

            triangulation_matches.append(match)

        added = 0
        for match in triangulation_matches:
            point = self._triangulate_match(previous, current, match)
            if point is None:
                continue

            point_id = max(self.slam_map.map_points, default=-1) + 1
            map_point = MapPoint(
                id=point_id,
                position=point,
                descriptor=current.descriptors[match.trainIdx].copy(),
            )
            self.slam_map.add_map_point(map_point)
            self.slam_map.add_observation(
                previous.id,
                point_id,
                match.queryIdx,
            )
            self.slam_map.add_observation(
                current.id,
                point_id,
                match.trainIdx,
            )
            added += 1

        return added

    def _triangulate_match(
        self,
        previous: KeyFrame,
        current: KeyFrame,
        match: cv2.DMatch,
    ) -> np.ndarray | None:
        """Triangulate one match and reject geometrically invalid points."""
        assert self.slam_map is not None

        center1 = previous.pose[:3, 3]
        center2 = current.pose[:3, 3]
        baseline = np.linalg.norm(center2 - center1)
        if baseline <= 1e-8:
            return None

        pose1_w2c = np.linalg.inv(previous.pose)
        pose2_w2c = np.linalg.inv(current.pose)

        rotation1 = previous.pose[:3, :3]
        rotation2 = current.pose[:3, :3]
        ray1 = rotation1 @ self._normalized_ray(
            previous.keypoints[match.queryIdx]
        )
        ray2 = rotation2 @ self._normalized_ray(
            current.keypoints[match.trainIdx]
        )
        cosine = np.clip(
            np.dot(ray1, ray2)
            / (np.linalg.norm(ray1) * np.linalg.norm(ray2)),
            -1.0,
            1.0,
        )
        angle = np.degrees(np.arccos(cosine))
        if angle < self.min_triangulation_angle:
            return None

        projection1 = self.camera_matrix @ pose1_w2c[:3, :]
        projection2 = self.camera_matrix @ pose2_w2c[:3, :]

        point1 = previous.keypoints[match.queryIdx].reshape(2, 1)
        point2 = current.keypoints[match.trainIdx].reshape(2, 1)

        homogeneous = cv2.triangulatePoints(
            projection1,
            projection2,
            point1,
            point2,
        ).reshape(4)

        if not np.isfinite(homogeneous).all() or abs(homogeneous[3]) < 1e-10:
            return None

        point_3d = homogeneous[:3] / homogeneous[3]
        camera_point1 = pose1_w2c[:3, :3] @ point_3d + pose1_w2c[:3, 3]
        camera_point2 = pose2_w2c[:3, :3] @ point_3d + pose2_w2c[:3, 3]

        if camera_point1[2] <= 0 or camera_point2[2] <= 0:
            return None

        projected1 = self.camera_matrix @ camera_point1
        projected2 = self.camera_matrix @ camera_point2
        pixel1 = projected1[:2] / projected1[2]
        pixel2 = projected2[:2] / projected2[2]

        error1 = np.linalg.norm(pixel1 - point1.reshape(2))
        error2 = np.linalg.norm(pixel2 - point2.reshape(2))
        if max(error1, error2) > self.max_reprojection_error:
            return None

        return point_3d.astype(np.float64)

    def _normalized_ray(self, point: np.ndarray) -> np.ndarray:
        """Convert an image point into a normalized camera ray."""
        homogeneous = np.linalg.inv(self.camera_matrix) @ np.array(
            [point[0], point[1], 1.0],
            dtype=np.float64,
        )
        return homogeneous / homogeneous[2]
