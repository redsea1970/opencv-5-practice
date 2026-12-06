"""Tests for panorama utilities."""

import cv2
import numpy as np
import pytest

from opencv_practice.panorama_utils import stitch_images


@pytest.fixture
def sample_images():
    """Create two valid test images."""
    image1 = np.zeros((100, 100, 3), dtype=np.uint8)
    image2 = np.full((100, 100, 3), 255, dtype=np.uint8)
    return [image1, image2]


def test_stitch_images_success(sample_images, monkeypatch):
    """Test successful panorama creation."""
    expected = np.zeros((100, 200, 3), dtype=np.uint8)

    class FakeStitcher:
        def stitch(self, images):
            assert len(images) == 2
            return cv2.Stitcher_OK, expected

    monkeypatch.setattr(
        cv2,
        "Stitcher_create",
        lambda mode: FakeStitcher(),
    )

    result = stitch_images(sample_images)

    assert result is expected


def test_stitch_images_rejects_invalid_container():
    """Test that images must be provided as a list or tuple."""
    with pytest.raises(ValueError, match="list or tuple"):
        stitch_images(np.zeros((10, 10, 3), dtype=np.uint8))


@pytest.mark.parametrize("images", [[], [np.zeros((10, 10, 3), dtype=np.uint8)]])
def test_stitch_images_requires_at_least_two_images(images):
    """Test that at least two images are required."""
    with pytest.raises(ValueError, match="At least two images"):
        stitch_images(images)


@pytest.mark.parametrize(
    "invalid_image",
    [
        None,
        np.array([], dtype=np.uint8),
    ],
)
def test_stitch_images_rejects_empty_images(invalid_image):
    """Test rejection of empty images."""
    with pytest.raises(ValueError, match="must not be empty"):
        stitch_images([invalid_image, np.zeros((10, 10, 3), dtype=np.uint8)])


@pytest.mark.parametrize(
    "invalid_image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
)
def test_stitch_images_rejects_invalid_channels(invalid_image):
    """Test rejection of images without three color channels."""
    valid_image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="3 color channels"):
        stitch_images([invalid_image, valid_image])


def test_stitch_images_rejects_invalid_dtype():
    """Test rejection of images with non-uint8 dtype."""
    image1 = np.zeros((10, 10, 3), dtype=np.float32)
    image2 = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="uint8 dtype"):
        stitch_images([image1, image2])


def test_stitch_images_handles_stitcher_error(sample_images, monkeypatch):
    """Test handling of OpenCV stitching errors."""

    class FakeStitcher:
        def stitch(self, images):
            return 1, None

    monkeypatch.setattr(
        cv2,
        "Stitcher_create",
        lambda mode: FakeStitcher(),
    )

    with pytest.raises(RuntimeError, match="OpenCV status: 1"):
        stitch_images(sample_images)


def test_stitch_images_handles_missing_panorama(sample_images, monkeypatch):
    """Test handling of missing panorama with successful status."""

    class FakeStitcher:
        def stitch(self, images):
            return cv2.Stitcher_OK, None

    monkeypatch.setattr(
        cv2,
        "Stitcher_create",
        lambda mode: FakeStitcher(),
    )

    with pytest.raises(RuntimeError, match="Could not stitch images"):
        stitch_images(sample_images)