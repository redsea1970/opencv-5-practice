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
