"""Tests for ORB feature detection and matching."""

import cv2
import numpy as np
import pytest

from opencv_practice.feature_utils import (
    detect_orb_features,
    draw_orb_features,
    match_orb_features,
)


@pytest.fixture
def textured_image():
    """Create an image with detectable ORB features."""
    image = np.zeros((300, 300, 3), dtype=np.uint8)

    for x in range(20, 280, 30):
        for y in range(20, 280, 30):
            cv2.rectangle(image, (x, y), (x + 12, y + 12), (255, 255, 255), -1)

    return image


def test_detect_orb_features(textured_image):
    keypoints, descriptors = detect_orb_features(textured_image)

    assert len(keypoints) > 0
    assert descriptors is not None
    assert descriptors.shape[1] == 32
    assert descriptors.dtype == np.uint8


def test_detect_orb_features_respects_limit(textured_image):
    keypoints, _ = detect_orb_features(textured_image, n_features=10)

    assert len(keypoints) <= 10


@pytest.mark.parametrize(
    "image",
    [None, np.array([])],
)
def test_detect_orb_features_empty_image(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        detect_orb_features(image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 4), dtype=np.uint8),
    ],
)
def test_detect_orb_features_invalid_channels(image):
    with pytest.raises(ValueError, match="3 color channels"):
        detect_orb_features(image)


@pytest.mark.parametrize("n_features", [0, -1, 1.5, True])
def test_detect_orb_features_invalid_count(textured_image, n_features):
    with pytest.raises(ValueError, match="positive integer"):
        detect_orb_features(textured_image, n_features)


def test_draw_orb_features(textured_image):
    keypoints, _ = detect_orb_features(textured_image)
    result = draw_orb_features(textured_image, keypoints)

    assert result.shape == textured_image.shape
    assert result.dtype == textured_image.dtype
    assert not np.shares_memory(result, textured_image)


@pytest.mark.parametrize(
    "image",
    [None, np.array([])],
)
def test_draw_orb_features_empty_image(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        draw_orb_features(image, [])


def test_draw_orb_features_invalid_channels():
    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError, match="3 color channels"):
        draw_orb_features(image, [])


def test_draw_orb_features_invalid_keypoints(textured_image):
    with pytest.raises(ValueError, match="list or tuple"):
        draw_orb_features(textured_image, "invalid")


def test_draw_orb_features_empty_keypoints(textured_image):
    result = draw_orb_features(textured_image, [])

    assert result.shape == textured_image.shape


def test_match_orb_features():
    descriptors = np.zeros((3, 32), dtype=np.uint8)
    descriptors[1] = 100
    descriptors[2] = 200

    matches = match_orb_features(descriptors, descriptors.copy())

    assert len(matches) == 3
    assert all(match.distance == 0 for match in matches)
    assert matches == sorted(matches, key=lambda match: match.distance)


@pytest.mark.parametrize(
    "descriptors1,descriptors2",
    [
        (None, np.zeros((1, 32), dtype=np.uint8)),
        (np.zeros((1, 32), dtype=np.uint8), None),
        (None, None),
    ],
)
def test_match_orb_features_missing_descriptors(descriptors1, descriptors2):
    assert match_orb_features(descriptors1, descriptors2) == []


@pytest.mark.parametrize(
    "descriptors1,descriptors2",
    [
        (np.zeros(32, dtype=np.uint8), np.zeros((1, 32), dtype=np.uint8)),
        (np.zeros((1, 32), dtype=np.uint8), np.zeros(32, dtype=np.uint8)),
    ],
)
def test_match_orb_features_invalid_dimensions(descriptors1, descriptors2):
    with pytest.raises(ValueError, match="two-dimensional"):
        match_orb_features(descriptors1, descriptors2)


@pytest.mark.parametrize(
    "descriptors1,descriptors2",
    [
        (np.zeros((1, 16), dtype=np.uint8), np.zeros((1, 32), dtype=np.uint8)),
        (np.zeros((1, 32), dtype=np.uint8), np.zeros((1, 16), dtype=np.uint8)),
    ],
)
def test_match_orb_features_invalid_width(descriptors1, descriptors2):
    with pytest.raises(ValueError, match="32 columns"):
        match_orb_features(descriptors1, descriptors2)


def test_match_orb_features_invalid_dtype():
    descriptors = np.zeros((1, 32), dtype=np.float32)

    with pytest.raises(ValueError, match="uint8"):
        match_orb_features(descriptors, descriptors)


def test_match_orb_features_no_matches():
    descriptors1 = np.zeros((1, 32), dtype=np.uint8)
    descriptors2 = np.full((1, 32), 255, dtype=np.uint8)

    assert match_orb_features(descriptors1, descriptors2) == []
@pytest.mark.parametrize(
    "max_distance",
    [0, -1, True, float("inf"), float("nan"), "invalid"],
)
def test_match_orb_features_invalid_max_distance(max_distance):
    descriptors = np.zeros((1, 32), dtype=np.uint8)

    with pytest.raises(ValueError, match="Maximum distance"):
        match_orb_features(descriptors, descriptors, max_distance)


def test_match_orb_features_empty_descriptors():
    descriptors1 = np.empty((0, 32), dtype=np.uint8)
    descriptors2 = np.zeros((1, 32), dtype=np.uint8)

    assert match_orb_features(descriptors1, descriptors2) == []
def test_detect_orb_features_without_keypoints():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    keypoints, descriptors = detect_orb_features(image)

    assert keypoints == []
    assert descriptors is None
from opencv_practice.feature_utils import (
    find_homography,
    match_orb_features_knn,
)


def test_match_orb_features_knn():
    descriptors1 = np.zeros((2, 32), dtype=np.uint8)
    descriptors2 = np.zeros((3, 32), dtype=np.uint8)

    descriptors2[1, 0] = 255
    descriptors2[2, 0] = 255
    descriptors2[2, 1] = 255

    matches = match_orb_features_knn(descriptors1, descriptors2)

    assert len(matches) == 2
    assert all(match.distance == 0 for match in matches)


def test_match_orb_features_knn_ratio_rejects_ambiguous_matches():
    descriptors1 = np.zeros((1, 32), dtype=np.uint8)
    descriptors2 = np.zeros((2, 32), dtype=np.uint8)

    descriptors2[0, :2] = 1
    descriptors2[1, :2] = 1

    assert match_orb_features_knn(descriptors1, descriptors2) == []


@pytest.mark.parametrize("ratio", [0, 1, -0.5, 1.5, True, float("inf"), float("nan"), "invalid"])
def test_match_orb_features_knn_invalid_ratio(ratio):
    descriptors = np.zeros((2, 32), dtype=np.uint8)

    with pytest.raises(ValueError, match="Ratio"):
        match_orb_features_knn(descriptors, descriptors, ratio)


@pytest.mark.parametrize(
    "descriptors1,descriptors2",
    [
        (None, np.zeros((2, 32), dtype=np.uint8)),
        (np.zeros((2, 32), dtype=np.uint8), None),
        (None, None),
    ],
)
def test_match_orb_features_knn_missing_descriptors(descriptors1, descriptors2):
    assert match_orb_features_knn(descriptors1, descriptors2) == []


def test_match_orb_features_knn_invalid_dimensions():
    descriptors1 = np.zeros(32, dtype=np.uint8)
    descriptors2 = np.zeros((2, 32), dtype=np.uint8)

    with pytest.raises(ValueError, match="two-dimensional"):
        match_orb_features_knn(descriptors1, descriptors2)


def test_match_orb_features_knn_invalid_width():
    descriptors1 = np.zeros((2, 16), dtype=np.uint8)
    descriptors2 = np.zeros((2, 32), dtype=np.uint8)

    with pytest.raises(ValueError, match="32 columns"):
        match_orb_features_knn(descriptors1, descriptors2)


def test_match_orb_features_knn_invalid_dtype():
    descriptors = np.zeros((2, 32), dtype=np.float32)

    with pytest.raises(ValueError, match="uint8"):
        match_orb_features_knn(descriptors, descriptors)


def test_match_orb_features_knn_insufficient_descriptors():
    descriptors1 = np.zeros((1, 32), dtype=np.uint8)
    descriptors2 = np.zeros((1, 32), dtype=np.uint8)

    assert match_orb_features_knn(descriptors1, descriptors2) == []


def create_test_keypoints(points):
    return [
        cv2.KeyPoint(float(x), float(y), 1)
        for x, y in points
    ]


def create_test_matches(count):
    return [
        cv2.DMatch(index, index, 0.0)
        for index in range(count)
    ]


def test_find_homography():
    points = [
        (10, 10),
        (100, 10),
        (100, 100),
        (10, 100),
        (50, 50),
    ]

    keypoints1 = create_test_keypoints(points)
    keypoints2 = create_test_keypoints(
        [(x + 20, y + 30) for x, y in points]
    )

    homography, mask = find_homography(
        keypoints1,
        keypoints2,
        create_test_matches(5),
    )

    assert homography is not None
    assert homography.shape == (3, 3)
    assert mask is not None
    assert mask.shape == (5, 1)
    assert np.all(mask == 1)


def test_find_homography_insufficient_matches():
    keypoints = create_test_keypoints([(10, 10), (20, 20), (30, 30)])

    homography, mask = find_homography(
        keypoints,
        keypoints,
        create_test_matches(3),
    )

    assert homography is None
    assert mask is None


@pytest.mark.parametrize(
    "threshold",
    [0, -1, True, float("inf"), float("nan"), "invalid"],
)
def test_find_homography_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="RANSAC threshold"):
        find_homography([], [], [], threshold)


@pytest.mark.parametrize(
    "keypoints1,keypoints2,matches,error",
    [
        ("invalid", [], [], "Keypoints1"),
        ([], "invalid", [], "Keypoints2"),
        ([], [], "invalid", "Matches"),
    ],
)
def test_find_homography_invalid_input_types(
    keypoints1,
    keypoints2,
    matches,
    error,
):
    with pytest.raises(ValueError, match=error):
        find_homography(keypoints1, keypoints2, matches)


def test_find_homography_invalid_match_indices():
    keypoints = create_test_keypoints([(10, 10)] * 4)
    matches = [
        cv2.DMatch(0, 0, 0.0),
        cv2.DMatch(1, 1, 0.0),
        cv2.DMatch(2, 2, 0.0),
        cv2.DMatch(3, 4, 0.0),
    ]

    with pytest.raises(ValueError, match="outside keypoint bounds"):
        find_homography(keypoints, keypoints, matches)


def test_find_homography_degenerate_points():
    points = [(10, 10), (20, 20), (30, 30), (40, 40)]
    keypoints = create_test_keypoints(points)

    homography, mask = find_homography(
        keypoints,
        keypoints,
        create_test_matches(4),
    )

    assert homography is None or homography.shape == (3, 3)
    assert mask is None or mask.shape == (4, 1)