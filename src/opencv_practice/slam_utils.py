"""Data structures for a monocular SLAM map."""

from dataclasses import dataclass, field

import numpy as np


def _validate_id(value: int, name: str) -> None:
    """Validate a non-negative integer identifier."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_descriptor(descriptor: np.ndarray) -> np.ndarray:
    """Validate a single ORB descriptor."""
    if not isinstance(descriptor, np.ndarray):
        raise ValueError("Descriptor must be a NumPy array")

    if descriptor.shape != (32,):
        raise ValueError("Descriptor must have shape (32,)")

    if descriptor.dtype != np.uint8:
        raise ValueError("Descriptor must have uint8 dtype")

    return np.ascontiguousarray(descriptor)


@dataclass
class MapPoint:
    """A 3D landmark observed in one or more keyframes."""

    id: int
    position: np.ndarray
    descriptor: np.ndarray
    observations: dict[int, int] = field(default_factory=dict)
    is_bad: bool = False

    def __post_init__(self) -> None:
        _validate_id(self.id, "MapPoint ID")

        if not isinstance(self.position, np.ndarray):
            raise ValueError("Position must be a NumPy array")

        if self.position.shape != (3,):
            raise ValueError("Position must have shape (3,)")

        if self.position.dtype.kind not in "iuf":
            raise ValueError("Position must contain numeric values")

        if not np.isfinite(self.position).all():
            raise ValueError("Position must contain finite values")

        self.position = np.ascontiguousarray(
            self.position,
            dtype=np.float64,
        )
        self.descriptor = _validate_descriptor(self.descriptor)

        if not isinstance(self.observations, dict):
            raise ValueError("Observations must be a dictionary")

        for keyframe_id, keypoint_index in self.observations.items():
            _validate_id(keyframe_id, "Keyframe ID")
            _validate_id(keypoint_index, "Keypoint index")

        if not isinstance(self.is_bad, bool):
            raise ValueError("is_bad must be a boolean")


@dataclass
class KeyFrame:
    """A selected camera frame with ORB features and camera pose."""

    id: int
    timestamp: float
    pose: np.ndarray
    keypoints: np.ndarray
    descriptors: np.ndarray
    map_point_ids: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_id(self.id, "KeyFrame ID")

        if (
            not isinstance(self.timestamp, (int, float))
            or isinstance(self.timestamp, bool)
            or not np.isfinite(self.timestamp)
            or self.timestamp < 0
        ):
            raise ValueError("Timestamp must be a non-negative number")

        if not isinstance(self.pose, np.ndarray):
            raise ValueError("Pose must be a NumPy array")

        if self.pose.shape != (4, 4):
            raise ValueError("Pose must have shape (4, 4)")

        if self.pose.dtype.kind not in "iuf":
            raise ValueError("Pose must contain numeric values")

        if not np.isfinite(self.pose).all():
            raise ValueError("Pose must contain finite values")

        if not np.allclose(self.pose[3], [0, 0, 0, 1]):
            raise ValueError("Pose must be a homogeneous transformation")

        self.pose = np.ascontiguousarray(self.pose, dtype=np.float64)

        if not isinstance(self.keypoints, np.ndarray):
            raise ValueError("Keypoints must be a NumPy array")

        if self.keypoints.ndim != 2 or self.keypoints.shape[1] != 2:
            raise ValueError("Keypoints must have shape (N, 2)")

        if self.keypoints.dtype.kind not in "iuf":
            raise ValueError("Keypoints must contain numeric values")

        if not np.isfinite(self.keypoints).all():
            raise ValueError("Keypoints must contain finite values")

        self.keypoints = np.ascontiguousarray(
            self.keypoints,
            dtype=np.float64,
        )

        if not isinstance(self.descriptors, np.ndarray):
            raise ValueError("Descriptors must be a NumPy array")

        if self.descriptors.ndim != 2 or self.descriptors.shape[1] != 32:
            raise ValueError("Descriptors must have shape (N, 32)")

        if self.descriptors.dtype != np.uint8:
            raise ValueError("Descriptors must have uint8 dtype")

        if len(self.keypoints) != len(self.descriptors):
            raise ValueError("Keypoints and descriptors must have equal length")

        self.descriptors = np.ascontiguousarray(self.descriptors)

        if not isinstance(self.map_point_ids, dict):
            raise ValueError("Map point associations must be a dictionary")

        for keypoint_index, map_point_id in self.map_point_ids.items():
            _validate_id(keypoint_index, "Keypoint index")
            _validate_id(map_point_id, "MapPoint ID")

            if keypoint_index >= len(self.keypoints):
                raise ValueError("Keypoint index is outside keypoint bounds")


@dataclass
class SLAMMap:
    """Container for keyframes and 3D map points."""

    keyframes: dict[int, KeyFrame] = field(default_factory=dict)
    map_points: dict[int, MapPoint] = field(default_factory=dict)

    def add_keyframe(self, keyframe: KeyFrame) -> None:
        """Add a keyframe to the map."""
        if not isinstance(keyframe, KeyFrame):
            raise ValueError("Expected a KeyFrame instance")

        if keyframe.id in self.keyframes:
            raise ValueError("KeyFrame ID already exists")

        if keyframe.map_point_ids:
            raise ValueError("Add keyframes before creating observations")

        self.keyframes[keyframe.id] = keyframe

    def add_map_point(self, map_point: MapPoint) -> None:
        """Add a 3D point to the map."""
        if not isinstance(map_point, MapPoint):
            raise ValueError("Expected a MapPoint instance")

        if map_point.id in self.map_points:
            raise ValueError("MapPoint ID already exists")

        if map_point.observations:
            raise ValueError("Add map points before creating observations")

        self.map_points[map_point.id] = map_point

    def add_observation(
        self,
        keyframe_id: int,
        map_point_id: int,
        keypoint_index: int,
    ) -> None:
        """Connect a keyframe feature with a 3D map point."""
        _validate_id(keyframe_id, "KeyFrame ID")
        _validate_id(map_point_id, "MapPoint ID")
        _validate_id(keypoint_index, "Keypoint index")

        if keyframe_id not in self.keyframes:
            raise ValueError("KeyFrame does not exist")

        if map_point_id not in self.map_points:
            raise ValueError("MapPoint does not exist")

        keyframe = self.keyframes[keyframe_id]
        map_point = self.map_points[map_point_id]

        if keypoint_index >= len(keyframe.keypoints):
            raise ValueError("Keypoint index is outside keypoint bounds")

        if keypoint_index in keyframe.map_point_ids:
            raise ValueError("Keypoint already has a map point")

        if keyframe_id in map_point.observations:
            raise ValueError("MapPoint is already observed in this keyframe")

        keyframe.map_point_ids[keypoint_index] = map_point_id
        map_point.observations[keyframe_id] = keypoint_index