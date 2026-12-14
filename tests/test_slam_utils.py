"""Tests for SLAM map data structures."""

import numpy as np
import pytest

from opencv_practice.slam_utils import (
    KeyFrame,
    MapPoint,
    SLAMMap,
    _validate_descriptor,
    _validate_id,
)


@pytest.fixture
def descriptor():
    return np.zeros(32, dtype=np.uint8)


@pytest.fixture
def map_point(descriptor):
    return MapPoint(
        id=1,
        position=np.array([1.0, 2.0, 3.0]),
        descriptor=descriptor.copy(),
    )


@pytest.fixture
def keyframe():
    return KeyFrame(
        id=1,
        timestamp=1.0,
        pose=np.eye(4),
        keypoints=np.array([[10.0, 20.0], [30.0, 40.0]]),
        descriptors=np.zeros((2, 32), dtype=np.uint8),
    )


@pytest.fixture
def slam_map(map_point, keyframe):
    result = SLAMMap()
    result.add_keyframe(keyframe)
    result.add_map_point(map_point)
    return result


@pytest.mark.parametrize("value", [-1, True, 1.5, "1"])
def test_validate_id_invalid(value):
    with pytest.raises(ValueError):
        _validate_id(value, "ID")


def test_validate_id_valid():
    _validate_id(0, "ID")


@pytest.mark.parametrize(
    "value",
    [
        None,
        np.zeros(31, dtype=np.uint8),
        np.zeros(32, dtype=np.float32),
    ],
)
def test_validate_descriptor_invalid(value):
    with pytest.raises(ValueError):
        _validate_descriptor(value)


def test_validate_descriptor_valid(descriptor):
    result = _validate_descriptor(descriptor)
    assert result.shape == (32,)
    assert result.dtype == np.uint8


@pytest.mark.parametrize("value", [-1, True, float("inf"), "bad"])
def test_map_point_invalid_id(value, descriptor):
    with pytest.raises(ValueError, match="ID"):
        MapPoint(value, np.zeros(3), descriptor)


@pytest.mark.parametrize(
    "position",
    [
        None,
        np.zeros(2),
        np.array(["a", "b", "c"]),
        np.array([0.0, np.nan, 0.0]),
    ],
)
def test_map_point_invalid_position(position, descriptor):
    with pytest.raises(ValueError):
        MapPoint(1, position, descriptor)


def test_map_point_invalid_descriptor():
    with pytest.raises(ValueError, match="Descriptor"):
        MapPoint(1, np.zeros(3), np.zeros(31, dtype=np.uint8))


@pytest.mark.parametrize(
    "observations",
    [
        [],
        {-1: 0},
        {0: -1},
        {True: 0},
    ],
)
def test_map_point_invalid_observations(descriptor, observations):
    with pytest.raises(ValueError):
        MapPoint(
            1,
            np.zeros(3),
            descriptor,
            observations=observations,
        )


def test_map_point_invalid_bad_flag(descriptor):
    with pytest.raises(ValueError, match="boolean"):
        MapPoint(1, np.zeros(3), descriptor, is_bad=1)


def test_map_point_valid(map_point):
    assert map_point.position.dtype == np.float64
    assert map_point.id == 1
    assert map_point.is_bad is False


@pytest.mark.parametrize("value", [-1, True, float("inf"), "bad"])
def test_keyframe_invalid_id(value):
    with pytest.raises(ValueError, match="ID"):
        KeyFrame(
            value, 0.0, np.eye(4), np.zeros((0, 2)),
            np.zeros((0, 32), dtype=np.uint8),
        )


@pytest.mark.parametrize("timestamp", [-1, True, float("nan"), "bad"])
def test_keyframe_invalid_timestamp(timestamp):
    with pytest.raises(ValueError, match="Timestamp"):
        KeyFrame(
            1, timestamp, np.eye(4), np.zeros((0, 2)),
            np.zeros((0, 32), dtype=np.uint8),
        )


@pytest.mark.parametrize(
    "pose",
    [
        None,
        np.eye(3),
        np.full((4, 4), np.nan),
        np.full((4, 4), "bad"),
    ],
)
def test_keyframe_invalid_pose(pose):
    with pytest.raises(ValueError):
        KeyFrame(
            1, 0.0, pose, np.zeros((0, 2)),
            np.zeros((0, 32), dtype=np.uint8),
        )


def test_keyframe_invalid_homogeneous_pose():
    pose = np.eye(4)
    pose[3, 0] = 1

    with pytest.raises(ValueError, match="homogeneous"):
        KeyFrame(
            1, 0.0, pose, np.zeros((0, 2)),
            np.zeros((0, 32), dtype=np.uint8),
        )


@pytest.mark.parametrize(
    "keypoints",
    [
        None,
        np.zeros(3),
        np.zeros((2, 3)),
        np.full((2, 2), np.nan),
        np.full((2, 2), "bad"),
    ],
)
def test_keyframe_invalid_keypoints(keypoints):
    with pytest.raises(ValueError):
        KeyFrame(
            1, 0.0, np.eye(4), keypoints,
            np.zeros((2, 32), dtype=np.uint8),
        )


@pytest.mark.parametrize(
    "descriptors",
    [
        None,
        np.zeros(32, dtype=np.uint8),
        np.zeros((2, 31), dtype=np.uint8),
        np.zeros((2, 32), dtype=np.float32),
    ],
)
def test_keyframe_invalid_descriptors(descriptors):
    with pytest.raises(ValueError):
        KeyFrame(
            1, 0.0, np.eye(4), np.zeros((2, 2)), descriptors,
        )


def test_keyframe_unequal_feature_counts():
    with pytest.raises(ValueError, match="equal length"):
        KeyFrame(
            1, 0.0, np.eye(4), np.zeros((1, 2)),
            np.zeros((2, 32), dtype=np.uint8),
        )


@pytest.mark.parametrize("associations", [[], {-1: 0}, {0: -1}, {2: 1}])
def test_keyframe_invalid_associations(associations):
    with pytest.raises(ValueError):
        KeyFrame(
            1, 0.0, np.eye(4), np.zeros((2, 2)),
            np.zeros((2, 32), dtype=np.uint8),
            map_point_ids=associations,
        )


def test_keyframe_valid(keyframe):
    assert keyframe.pose.dtype == np.float64
    assert keyframe.keypoints.shape == (2, 2)
    assert keyframe.descriptors.shape == (2, 32)


def test_add_keyframe(slam_map):
    assert 1 in slam_map.keyframes


def test_add_map_point(slam_map):
    assert 1 in slam_map.map_points


@pytest.mark.parametrize("value", [None, "bad"])
def test_add_invalid_keyframe(value):
    with pytest.raises(ValueError, match="KeyFrame instance"):
        SLAMMap().add_keyframe(value)


@pytest.mark.parametrize("value", [None, "bad"])
def test_add_invalid_map_point(value):
    with pytest.raises(ValueError, match="MapPoint instance"):
        SLAMMap().add_map_point(value)


def test_add_duplicate_keyframe(slam_map, keyframe):
    with pytest.raises(ValueError, match="already exists"):
        slam_map.add_keyframe(keyframe)


def test_add_duplicate_map_point(slam_map, map_point):
    with pytest.raises(ValueError, match="already exists"):
        slam_map.add_map_point(map_point)


def test_add_keyframe_with_existing_associations(keyframe):
    keyframe.map_point_ids[0] = 1

    with pytest.raises(ValueError, match="before creating observations"):
        SLAMMap().add_keyframe(keyframe)


def test_add_map_point_with_existing_observations(map_point):
    map_point.observations[1] = 0

    with pytest.raises(ValueError, match="before creating observations"):
        SLAMMap().add_map_point(map_point)


def test_add_observation(slam_map):
    slam_map.add_observation(1, 1, 0)

    assert slam_map.keyframes[1].map_point_ids == {0: 1}
    assert slam_map.map_points[1].observations == {1: 0}


@pytest.mark.parametrize(
    "keyframe_id,map_point_id,keypoint_index",
    [
        (-1, 1, 0),
        (1, -1, 0),
        (1, 1, -1),
        (True, 1, 0),
    ],
)
def test_add_observation_invalid_ids(
    slam_map,
    keyframe_id,
    map_point_id,
    keypoint_index,
):
    with pytest.raises(ValueError):
        slam_map.add_observation(
            keyframe_id,
            map_point_id,
            keypoint_index,
        )


def test_add_observation_missing_keyframe(slam_map):
    with pytest.raises(ValueError, match="KeyFrame does not exist"):
        slam_map.add_observation(99, 1, 0)


def test_add_observation_missing_map_point(slam_map):
    with pytest.raises(ValueError, match="MapPoint does not exist"):
        slam_map.add_observation(1, 99, 0)


def test_add_observation_invalid_keypoint_index(slam_map):
    with pytest.raises(ValueError, match="outside keypoint bounds"):
        slam_map.add_observation(1, 1, 99)


def test_add_observation_duplicate_keypoint(slam_map, descriptor):
    second_point = MapPoint(
        id=2,
        position=np.array([2.0, 3.0, 4.0]),
        descriptor=descriptor.copy(),
    )
    slam_map.add_map_point(second_point)
    slam_map.add_observation(1, 1, 0)

    with pytest.raises(ValueError, match="already has a map point"):
        slam_map.add_observation(1, 2, 0)


def test_add_observation_duplicate_map_point(slam_map):
    second_keyframe = KeyFrame(
        id=2,
        timestamp=2.0,
        pose=np.eye(4),
        keypoints=np.zeros((2, 2)),
        descriptors=np.zeros((2, 32), dtype=np.uint8),
    )
    slam_map.add_keyframe(second_keyframe)

    slam_map.add_observation(1, 1, 0)
    slam_map.add_observation(2, 1, 1)

    assert slam_map.map_points[1].observations == {
        1: 0,
        2: 1,
    }

def test_keyframe_valid_existing_association():
    keyframe = KeyFrame(
        id=1,
        timestamp=1.0,
        pose=np.eye(4),
        keypoints=np.zeros((2, 2)),
        descriptors=np.zeros((2, 32), dtype=np.uint8),
        map_point_ids={0: 1},
    )

    assert keyframe.map_point_ids == {0: 1}


def test_add_observation_same_map_point_twice_in_keyframe(slam_map):
    slam_map.add_observation(1, 1, 0)

    with pytest.raises(ValueError, match="already observed"):
        slam_map.add_observation(1, 1, 1)