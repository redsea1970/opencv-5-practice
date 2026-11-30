import cv2
import numpy as np
import pytest

from opencv_practice.image_utils import (
    convert_to_grayscale,
    create_blank_image,
    detect_edges,
    get_image_info,
    load_image,
    resize_image,
    save_image,
    split_color_channels,
)


def test_create_blank_image():
    image = create_blank_image(640, 480)

    assert image.shape == (480, 640, 3)
    assert image.dtype == np.uint8
    assert np.all(image == 0)


def test_create_colored_image():
    image = create_blank_image(100, 50, color=(255, 0, 0))

    assert image.shape == (50, 100, 3)
    assert np.all(image == (255, 0, 0))


@pytest.mark.parametrize(
    "width,height",
    [(0, 100), (100, 0), (-1, 100), (100, -1)],
)
def test_invalid_dimensions(width, height):
    with pytest.raises(ValueError):
        create_blank_image(width, height)


def test_get_image_info():
    image = create_blank_image(320, 240)

    info = get_image_info(image)

    assert info == {
        "width": 320,
        "height": 240,
        "channels": 3,
        "dtype": "uint8",
    }


def test_save_image(tmp_path):
    image = create_blank_image(64, 48, color=(0, 255, 0))
    image_path = tmp_path / "test_image.png"

    assert save_image(str(image_path), image)
    assert image_path.exists()

    loaded = cv2.imread(str(image_path))
    assert loaded.shape == (48, 64, 3)


def test_save_empty_image():
    with pytest.raises(ValueError):
        save_image("empty.png", np.array([]))


def test_get_grayscale_image_info():
    image = np.zeros((100, 200), dtype=np.uint8)

    info = get_image_info(image)

    assert info == {
        "width": 200,
        "height": 100,
        "channels": 1,
        "dtype": "uint8",
    }


@pytest.mark.parametrize("image", [None, np.array([])])
def test_get_empty_image_info(image):
    with pytest.raises(ValueError):
        get_image_info(image)


def test_load_image(tmp_path):
    image = create_blank_image(64, 48, color=(0, 255, 0))
    image_path = tmp_path / "test_load.png"
    cv2.imwrite(str(image_path), image)

    loaded = load_image(str(image_path))

    assert loaded.shape == (48, 64, 3)
    assert np.array_equal(loaded, image)


def test_load_missing_image(tmp_path):
    image_path = tmp_path / "missing.png"

    with pytest.raises(FileNotFoundError):
        load_image(str(image_path))



def test_resize_image():
    image = create_blank_image(640, 480, color=(0, 255, 0))

    resized = resize_image(image, 320, 240)

    assert resized.shape == (240, 320, 3)
    assert resized.dtype == np.uint8
    assert np.all(resized == (0, 255, 0))
    assert image.shape == (480, 640, 3)


@pytest.mark.parametrize(
    "width,height",
    [(0, 100), (100, 0), (-1, 100), (100, -1)],
)
def test_resize_image_invalid_dimensions(width, height):
    image = create_blank_image(100, 100)

    with pytest.raises(ValueError):
        resize_image(image, width, height)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_resize_empty_image(image):
    with pytest.raises(ValueError):
        resize_image(image, 100, 100)



def test_convert_to_grayscale():
    image = create_blank_image(100, 50, color=(255, 0, 0))

    grayscale = convert_to_grayscale(image)

    expected = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    assert grayscale.shape == (50, 100)
    assert grayscale.dtype == np.uint8
    assert np.array_equal(grayscale, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_convert_empty_image_to_grayscale(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        convert_to_grayscale(image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((50, 100), dtype=np.uint8),
        np.zeros((50, 100, 4), dtype=np.uint8),
    ],
)
def test_convert_invalid_channels_to_grayscale(image):
    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        convert_to_grayscale(image)

def test_split_color_channels():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[:] = (10, 20, 30)

    blue, green, red = split_color_channels(image)

    assert blue.shape == (50, 100)
    assert green.shape == (50, 100)
    assert red.shape == (50, 100)

    assert np.all(blue == 10)
    assert np.all(green == 20)
    assert np.all(red == 30)

@pytest.mark.parametrize("image", [None, np.array([])])
def test_split_color_channels_empty_image(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        split_color_channels(image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((50, 100), dtype=np.uint8),
        np.zeros((50, 100, 4), dtype=np.uint8),
    ],
)
def test_split_color_channels_invalid_channels(image):
    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        split_color_channels(image)


def test_detect_edges():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (80, 80), (255, 255, 255), -1)

    edges = detect_edges(image)

    assert edges.shape == (100, 100)
    assert edges.dtype == np.uint8
    assert np.count_nonzero(edges) > 0


def test_detect_edges_custom_thresholds():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (40, 40), (255, 255, 255), -1)

    result = detect_edges(image, 50, 150)
    expected = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 50, 150)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_detect_edges_empty_image(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        detect_edges(image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
)
def test_detect_edges_invalid_channels(image):
    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        detect_edges(image)


@pytest.mark.parametrize(
    ("threshold1", "threshold2"),
    [(-1, 100), (100, -1), (100, 100), (200, 100)],
)
def test_detect_edges_invalid_thresholds(threshold1, threshold2):
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(
        ValueError,
        match="Thresholds must be non-negative and threshold1 < threshold2",
    ):
        detect_edges(image, threshold1, threshold2)
