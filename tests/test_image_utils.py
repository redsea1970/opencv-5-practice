import cv2
import numpy as np
import pytest

from opencv_practice.image_utils import (
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    match_template,
    approximate_contour,
    adaptive_threshold,
    affine_transform,
    bilateral_filter,
    binary_threshold,
    calculate_grayscale_histogram,
    calculate_color_histograms,
    calculate_laplacian,
    calculate_scharr_gradient,
    calculate_sobel_gradient,
    contour_area,
    contour_perimeter,
    convert_to_grayscale,
    convert_to_hsv,
    convert_to_lab,
    segment_color_hsv,
    convex_hull,
    closing_image,
    create_blank_image,
    draw_contours,
    detect_edges,
    detect_lines,
    detect_circles,
    dilate_image,
    erode_image,
    equalize_histogram,
    find_contours,
    gaussian_blur,
    get_image_info,
    otsu_threshold,
    perspective_transform,
    load_image,
    load_real_world_dataset,
    median_blur,
    non_local_means_denoising,
    opening_image,
    resize_image,
    rotate_image,
    translate_image,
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

def test_load_real_world_dataset(tmp_path):
    root = tmp_path / "real_world"
    landscape_dir = root / "landscape"
    vehicles_dir = root / "vehicles"

    landscape_dir.mkdir(parents=True)
    vehicles_dir.mkdir()

    image = create_blank_image(64, 48, color=(0, 255, 0))
    cv2.imwrite(str(landscape_dir / "landscape.jpg"), image)
    cv2.imwrite(str(vehicles_dir / "vehicle.png"), image)

    (landscape_dir / "notes.txt").write_text("Not an image")

    dataset = load_real_world_dataset(root)

    assert len(dataset) == 2
    assert [item["category"] for item in dataset] == [
        "landscape",
        "vehicles",
    ]
    assert all(item["image"].shape == (48, 64, 3) for item in dataset)


def test_load_real_world_dataset_by_category(tmp_path):
    root = tmp_path / "real_world"
    landscape_dir = root / "landscape"
    vehicles_dir = root / "vehicles"

    landscape_dir.mkdir(parents=True)
    vehicles_dir.mkdir()

    image = create_blank_image(64, 48)
    cv2.imwrite(str(landscape_dir / "landscape.jpg"), image)
    cv2.imwrite(str(vehicles_dir / "vehicle.jpg"), image)

    dataset = load_real_world_dataset(root, category="landscape")

    assert len(dataset) == 1
    assert dataset[0]["category"] == "landscape"
    assert dataset[0]["path"].name == "landscape.jpg"


def test_load_real_world_dataset_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_real_world_dataset(tmp_path / "missing")


def test_load_real_world_dataset_unknown_category(tmp_path):
    root = tmp_path / "real_world"
    root.mkdir()

    with pytest.raises(ValueError, match="Unknown dataset category"):
        load_real_world_dataset(root, category="unknown")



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



def test_convert_to_hsv():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[:] = (0, 0, 255)

    result = convert_to_hsv(image)
    expected = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


def test_convert_to_lab():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[:] = (0, 0, 255)

    result = convert_to_lab(image)
    expected = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("function", [convert_to_hsv, convert_to_lab])
@pytest.mark.parametrize("image", [None, np.array([])])
def test_color_conversion_empty_image(function, image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        function(image)


@pytest.mark.parametrize("function", [convert_to_hsv, convert_to_lab])
@pytest.mark.parametrize(
    "image",
    [
        np.zeros((50, 100), dtype=np.uint8),
        np.zeros((50, 100, 4), dtype=np.uint8),
    ],
)
def test_color_conversion_invalid_channels(function, image):
    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        function(image)


def test_segment_color_hsv():
    image = np.zeros((10, 30, 3), dtype=np.uint8)
    image[:, :10] = (0, 0, 255)
    image[:, 10:20] = (0, 255, 0)
    image[:, 20:] = (255, 0, 0)

    mask = segment_color_hsv(image, (0, 100, 100), (10, 255, 255))

    assert mask.shape == image.shape[:2]
    assert mask.dtype == np.uint8
    assert np.all(mask[:, :10] == 255)
    assert np.all(mask[:, 10:] == 0)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_segment_color_hsv_empty_image(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        segment_color_hsv(image, (0, 100, 100), (10, 255, 255))


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
)
def test_segment_color_hsv_invalid_channels(image):
    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        segment_color_hsv(image, (0, 100, 100), (10, 255, 255))


@pytest.mark.parametrize(
    "lower,upper",
    [
        ([0, 100, 100], (10, 255, 255)),
        ((0, 100, 100), [10, 255, 255]),
        ((0, 100), (10, 255, 255)),
        ((0, 100, 100), (10, 255)),
    ],
)
def test_segment_color_hsv_invalid_bound_structure(lower, upper):
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(
        ValueError, match="HSV bounds must be tuples of three integers"
    ):
        segment_color_hsv(image, lower, upper)


@pytest.mark.parametrize(
    "lower,upper",
    [
        ((0, 100.5, 100), (10, 255, 255)),
        ((0, 100, 100), (10, 255, True)),
    ],
)
def test_segment_color_hsv_non_integer_bounds(lower, upper):
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="HSV bounds must contain integers"):
        segment_color_hsv(image, lower, upper)


@pytest.mark.parametrize(
    "lower,upper",
    [
        ((-1, 0, 0), (10, 255, 255)),
        ((0, 0, 0), (180, 255, 255)),
        ((20, 0, 0), (10, 255, 255)),
    ],
)
def test_segment_color_hsv_invalid_range(lower, upper):
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="Invalid HSV range"):
        segment_color_hsv(image, lower, upper)


@pytest.mark.parametrize(
    "lower,upper",
    [
        ((0, 0, 0), (10, -1, 255)),
        ((180, 0, 0), (179, 255, 255)),
    ],
)
def test_segment_color_hsv_bounds_outside_limits(lower, upper):
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="Invalid HSV range"):
        segment_color_hsv(image, lower, upper)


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


def test_gaussian_blur():

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (80, 80), (255, 255, 255), -1)

    blurred = gaussian_blur(image)
    expected = cv2.GaussianBlur(image, (5, 5), 0)

    assert blurred.shape == image.shape
    assert blurred.dtype == np.uint8
    np.testing.assert_array_equal(blurred, expected)


def test_gaussian_blur_custom_kernel():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = gaussian_blur(image, (3, 7))
    expected = cv2.GaussianBlur(image, (3, 7), 0)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_gaussian_blur_empty_image(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        gaussian_blur(image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
)
def test_gaussian_blur_invalid_channels(image):

    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        gaussian_blur(image)


@pytest.mark.parametrize(
    "kernel_size",
    [
        (0, 3),
        (3, 0),
        (-1, 3),
        (3, -1),
        (2, 3),
        (3, 2),
        (2, 2),
        (3.5, 3),
        ("3", 3),
        (None, 3),
        None,
    ],
)
def test_gaussian_blur_invalid_kernel(kernel_size):

    image = create_blank_image(10, 10)

    with pytest.raises(
        ValueError,
        match="Kernel dimensions must be positive odd integers",
    ):
        gaussian_blur(image, kernel_size)


def test_median_blur():

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:80, 20:80] = 255
    image[10, 10] = (255, 255, 255)

    result = median_blur(image)
    expected = cv2.medianBlur(image, 5)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


def test_median_blur_custom_kernel():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = median_blur(image, 3)
    expected = cv2.medianBlur(image, 3)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_median_blur_empty_image(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        median_blur(image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
)
def test_median_blur_invalid_channels(image):

    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        median_blur(image)


@pytest.mark.parametrize("kernel_size", [0, -1, 2, 4, 2.5, None])
def test_median_blur_invalid_kernel(kernel_size):

    image = create_blank_image(10, 10)

    with pytest.raises(
        ValueError,
        match="Kernel size must be a positive odd integer",
    ):
        median_blur(image, kernel_size)


def test_bilateral_filter():

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:80, 20:80] = 255

    result = bilateral_filter(image)
    expected = cv2.bilateralFilter(image, 9, 75, 75)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


def test_bilateral_filter_custom_parameters():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = bilateral_filter(image, 5, 50, 50)
    expected = cv2.bilateralFilter(image, 5, 50, 50)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_bilateral_filter_empty_image(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        bilateral_filter(image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
)
def test_bilateral_filter_invalid_channels(image):

    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        bilateral_filter(image)


@pytest.mark.parametrize("diameter", [0, -1, 2.5, None])
def test_bilateral_filter_invalid_diameter(diameter):

    image = create_blank_image(10, 10)

    with pytest.raises(ValueError, match="Diameter must be a positive integer"):
        bilateral_filter(image, diameter)


@pytest.mark.parametrize(
    ("sigma_color", "sigma_space"),
    [
        (0, 75),
        (-1, 75),
        (75, 0),
        (75, -1),
    ],
)
def test_bilateral_filter_invalid_sigma(sigma_color, sigma_space):

    image = create_blank_image(10, 10)

    with pytest.raises(ValueError, match="Sigma values must be positive"):
        bilateral_filter(image, 9, sigma_color, sigma_space)


def test_non_local_means_denoising():

    image = np.zeros((50, 50, 3), dtype=np.uint8)
    image[10:40, 10:40] = 255

    result = non_local_means_denoising(image)
    expected = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


def test_non_local_means_denoising_custom_parameters():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = non_local_means_denoising(image, 5, 6, 3, 11)
    expected = cv2.fastNlMeansDenoisingColored(image, None, 5, 6, 3, 11)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_non_local_means_denoising_empty_image(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        non_local_means_denoising(image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
)
def test_non_local_means_denoising_invalid_channels(image):

    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        non_local_means_denoising(image)


@pytest.mark.parametrize(("h", "h_color"), [(-1, 10), (10, -1)])
def test_non_local_means_denoising_invalid_strengths(h, h_color):

    image = create_blank_image(10, 10)

    with pytest.raises(
        ValueError,
        match="Denoising strengths must be non-negative",
    ):
        non_local_means_denoising(image, h, h_color)


@pytest.mark.parametrize("window_size", [0, -1, 2, 4, 2.5, None])
def test_non_local_means_denoising_invalid_template_window(window_size):

    image = create_blank_image(10, 10)

    with pytest.raises(
        ValueError,
        match="Template window size must be a positive odd integer",
    ):
        non_local_means_denoising(image, template_window_size=window_size)


@pytest.mark.parametrize("window_size", [0, -1, 2, 4, 2.5, None])
def test_non_local_means_denoising_invalid_search_window(window_size):

    image = create_blank_image(10, 10)

    with pytest.raises(
        ValueError,
        match="Search window size must be a positive odd integer",
    ):
        non_local_means_denoising(image, search_window_size=window_size)
def test_erode_image_default():

    image = create_blank_image(50, 50, color=(255, 255, 255))
    image[10:40, 10:40] = (0, 0, 0)

    result = erode_image(image)

    kernel = np.ones((5, 5), dtype=np.uint8)
    expected = cv2.erode(image, kernel, iterations=1)

    np.testing.assert_array_equal(result, expected)


def test_erode_image_custom_kernel():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = erode_image(image, kernel_size=3)

    kernel = np.ones((3, 3), dtype=np.uint8)
    expected = cv2.erode(image, kernel, iterations=1)

    np.testing.assert_array_equal(result, expected)


def test_erode_image_custom_iterations():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = erode_image(image, iterations=2)

    kernel = np.ones((5, 5), dtype=np.uint8)
    expected = cv2.erode(image, kernel, iterations=2)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_erode_image_empty(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        erode_image(image)


def test_erode_image_invalid_channels():

    image = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        erode_image(image)


@pytest.mark.parametrize("kernel_size", [0, -1, 2.5, None])
def test_erode_image_invalid_kernel(kernel_size):

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Kernel size must be a positive integer"):
        erode_image(image, kernel_size=kernel_size)


@pytest.mark.parametrize("iterations", [0, -1, 1.5, None])
def test_erode_image_invalid_iterations(iterations):

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Iterations must be a positive integer"):
        erode_image(image, iterations=iterations)
def test_dilate_image_default():

    image = create_blank_image(50, 50)
    image[20:30, 20:30] = (255, 255, 255)

    result = dilate_image(image)

    kernel = np.ones((5, 5), dtype=np.uint8)
    expected = cv2.dilate(image, kernel, iterations=1)

    np.testing.assert_array_equal(result, expected)


def test_dilate_image_custom_kernel():

    image = create_blank_image(50, 50)
    image[20:30, 20:30] = (255, 255, 255)

    result = dilate_image(image, kernel_size=3)

    kernel = np.ones((3, 3), dtype=np.uint8)
    expected = cv2.dilate(image, kernel, iterations=1)

    np.testing.assert_array_equal(result, expected)


def test_dilate_image_custom_iterations():

    image = create_blank_image(50, 50)
    image[20:30, 20:30] = (255, 255, 255)

    result = dilate_image(image, iterations=2)

    kernel = np.ones((5, 5), dtype=np.uint8)
    expected = cv2.dilate(image, kernel, iterations=2)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_dilate_image_empty(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        dilate_image(image)


def test_dilate_image_invalid_channels():

    image = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        dilate_image(image)


@pytest.mark.parametrize("kernel_size", [0, -1, 2.5, None])
def test_dilate_image_invalid_kernel(kernel_size):

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Kernel size must be a positive integer"):
        dilate_image(image, kernel_size=kernel_size)


@pytest.mark.parametrize("iterations", [0, -1, 1.5, None])
def test_dilate_image_invalid_iterations(iterations):

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Iterations must be a positive integer"):
        dilate_image(image, iterations=iterations)
def test_opening_image_default():

    image = create_blank_image(50, 50)
    image[10:40, 10:40] = (255, 255, 255)
    image[2:4, 2:4] = (255, 255, 255)

    result = opening_image(image)

    kernel = np.ones((5, 5), dtype=np.uint8)
    expected = cv2.morphologyEx(
        image,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1,
    )

    np.testing.assert_array_equal(result, expected)


def test_opening_image_custom_kernel():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = opening_image(image, kernel_size=3)

    kernel = np.ones((3, 3), dtype=np.uint8)
    expected = cv2.morphologyEx(
        image,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1,
    )

    np.testing.assert_array_equal(result, expected)


def test_opening_image_custom_iterations():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = opening_image(image, iterations=2)

    kernel = np.ones((5, 5), dtype=np.uint8)
    expected = cv2.morphologyEx(
        image,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2,
    )

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_opening_image_empty(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        opening_image(image)


def test_opening_image_invalid_channels():

    image = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        opening_image(image)


@pytest.mark.parametrize("kernel_size", [0, -1, 2.5, None])
def test_opening_image_invalid_kernel(kernel_size):

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Kernel size must be a positive integer"):
        opening_image(image, kernel_size=kernel_size)


@pytest.mark.parametrize("iterations", [0, -1, 1.5, None])
def test_opening_image_invalid_iterations(iterations):

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Iterations must be a positive integer"):
        opening_image(image, iterations=iterations)
def test_closing_image_default():

    image = create_blank_image(50, 50, color=(255, 255, 255))
    image[20:30, 20:30] = (0, 0, 0)
    image[23:25, 23:25] = (255, 255, 255)

    result = closing_image(image)

    kernel = np.ones((5, 5), dtype=np.uint8)
    expected = cv2.morphologyEx(
        image,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1,
    )

    np.testing.assert_array_equal(result, expected)


def test_closing_image_custom_kernel():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = closing_image(image, kernel_size=3)

    kernel = np.ones((3, 3), dtype=np.uint8)
    expected = cv2.morphologyEx(
        image,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1,
    )

    np.testing.assert_array_equal(result, expected)


def test_closing_image_custom_iterations():

    image = create_blank_image(50, 50, color=(255, 255, 255))

    result = closing_image(image, iterations=2)

    kernel = np.ones((5, 5), dtype=np.uint8)
    expected = cv2.morphologyEx(
        image,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2,
    )

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_closing_image_empty(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        closing_image(image)


def test_closing_image_invalid_channels():

    image = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError, match="Image must have 3 color channels"):
        closing_image(image)


@pytest.mark.parametrize("kernel_size", [0, -1, 2.5, None])
def test_closing_image_invalid_kernel(kernel_size):

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Kernel size must be a positive integer"):
        closing_image(image, kernel_size=kernel_size)


@pytest.mark.parametrize("iterations", [0, -1, 1.5, None])
def test_closing_image_invalid_iterations(iterations):

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Iterations must be a positive integer"):
        closing_image(image, iterations=iterations)
def test_find_contours_detects_rectangle():

    image = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (80, 80), 255, -1)

    contours, hierarchy = find_contours(image)

    assert len(contours) == 1
    assert hierarchy is not None
    assert cv2.contourArea(contours[0]) > 0


def test_find_contours_empty_image():

    image = np.zeros((100, 100), dtype=np.uint8)

    contours, hierarchy = find_contours(image)

    assert len(contours) == 0
    assert hierarchy is None


def test_find_contours_rejects_color_image():

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="single-channel"):
        find_contours(image)


def test_find_contours_rejects_empty_input():

    with pytest.raises(ValueError, match="must not be empty"):
        find_contours(np.array([], dtype=np.uint8))
def test_draw_contours_draws_on_copy():

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    gray = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(gray, (20, 20), (80, 80), 255, -1)
    contours, _ = find_contours(gray)

    result = draw_contours(image, contours)

    assert result.shape == image.shape
    assert np.any(result != 0)
    assert np.all(image == 0)


def test_draw_contours_empty_list():

    image = np.zeros((50, 50, 3), dtype=np.uint8)

    result = draw_contours(image, [])

    np.testing.assert_array_equal(result, image)
    assert result is not image


def test_draw_contours_rejects_grayscale():

    image = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError, match="3 color channels"):
        draw_contours(image, [])


def test_draw_contours_rejects_empty_image():

    with pytest.raises(ValueError, match="must not be empty"):
        draw_contours(np.array([], dtype=np.uint8), [])


def test_draw_contours_rejects_invalid_thickness():

    image = np.zeros((50, 50, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="positive integer"):
        draw_contours(image, [], thickness=0)
def test_contour_area():

    contour = np.array(
        [[[20, 20]], [[80, 20]], [[80, 80]], [[20, 80]]],
        dtype=np.int32,
    )

    assert contour_area(contour) == 3600.0


def test_contour_area_zero():

    contour = np.array(
        [[[10, 10]], [[20, 20]], [[30, 30]]],
        dtype=np.int32,
    )

    assert contour_area(contour) == 0.0


def test_contour_area_rejects_empty_contour():

    with pytest.raises(ValueError, match="Contour must not be empty"):
        contour_area(np.array([], dtype=np.int32))


def test_contour_area_rejects_none():

    with pytest.raises(ValueError, match="Contour must not be empty"):
        contour_area(None)
def test_contour_perimeter():

    contour = np.array(
        [[[20, 20]], [[80, 20]], [[80, 80]], [[20, 80]]],
        dtype=np.int32,
    )

    assert contour_perimeter(contour) == 240.0


def test_contour_perimeter_open_contour():

    contour = np.array(
        [[[10, 10]], [[20, 10]], [[20, 20]]],
        dtype=np.int32,
    )

    assert contour_perimeter(contour) == pytest.approx(20 + 10 * np.sqrt(2))


def test_contour_perimeter_rejects_empty_contour():

    with pytest.raises(ValueError, match="Contour must not be empty"):
        contour_perimeter(np.array([], dtype=np.int32))


def test_contour_perimeter_rejects_none():

    with pytest.raises(ValueError, match="Contour must not be empty"):
        contour_perimeter(None)
def test_approximate_contour_reduces_points():

    contour = np.array(
        [
            [[20, 20]],
            [[40, 20]],
            [[60, 20]],
            [[80, 20]],
            [[80, 40]],
            [[80, 60]],
            [[80, 80]],
            [[60, 80]],
            [[40, 80]],
            [[20, 80]],
            [[20, 60]],
            [[20, 40]],
        ],
        dtype=np.int32,
    )

    result = approximate_contour(contour)

    assert len(result) == 4


def test_approximate_contour_preserves_rectangle_area():

    contour = np.array(
        [[[20, 20]], [[80, 20]], [[80, 80]], [[20, 80]]],
        dtype=np.int32,
    )

    result = approximate_contour(contour)

    assert cv2.contourArea(result) == 3600.0


def test_approximate_contour_rejects_empty_contour():

    with pytest.raises(ValueError, match="Contour must not be empty"):
        approximate_contour(np.array([], dtype=np.int32))


@pytest.mark.parametrize("epsilon", [0, -0.1, "invalid", None])
def test_approximate_contour_rejects_invalid_epsilon(epsilon):

    contour = np.array(
        [[[20, 20]], [[80, 20]], [[80, 80]], [[20, 80]]],
        dtype=np.int32,
    )

    with pytest.raises(ValueError, match="Epsilon must be a positive number"):
        approximate_contour(contour, epsilon)
def test_convex_hull():

    contour = np.array(
        [[[20, 20]], [[80, 20]], [[50, 50]], [[80, 80]], [[20, 80]]],
        dtype=np.int32,
    )

    result = convex_hull(contour)

    assert len(result) == 4
    assert cv2.contourArea(result) >= cv2.contourArea(contour)


def test_convex_hull_of_convex_contour():

    contour = np.array(
        [[[20, 20]], [[80, 20]], [[80, 80]], [[20, 80]]],
        dtype=np.int32,
    )

    result = convex_hull(contour)

    assert cv2.contourArea(result) == 3600.0


def test_convex_hull_rejects_empty_contour():

    with pytest.raises(ValueError, match="Contour must not be empty"):
        convex_hull(np.array([], dtype=np.int32))


def test_convex_hull_rejects_none():

    with pytest.raises(ValueError, match="Contour must not be empty"):
        convex_hull(None)
def test_binary_threshold():

    image = np.array([[0, 100, 150, 255]], dtype=np.uint8)

    result = binary_threshold(image)

    expected = np.array([[0, 0, 255, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(result, expected)


def test_binary_threshold_custom_parameters():

    image = np.array([[50, 100, 150, 200]], dtype=np.uint8)

    result = binary_threshold(image, threshold=100, max_value=200)

    expected = np.array([[0, 0, 200, 200]], dtype=np.uint8)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("image", [None, np.array([], dtype=np.uint8)])
def test_binary_threshold_rejects_empty_image(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        binary_threshold(image)


def test_binary_threshold_rejects_color_image():

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Image must be single-channel"):
        binary_threshold(image)


@pytest.mark.parametrize("threshold", [-1, 256, "invalid", None])
def test_binary_threshold_rejects_invalid_threshold(threshold):

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="Threshold must be between 0 and 255"):
        binary_threshold(image, threshold=threshold)


@pytest.mark.parametrize("max_value", [-1, 256, "invalid", None])
def test_binary_threshold_rejects_invalid_max_value(max_value):

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="Max value must be between 0 and 255"):
        binary_threshold(image, max_value=max_value)
def test_adaptive_threshold_gaussian():

    image = np.full((50, 50), 255, dtype=np.uint8)
    image[15:35, 15:35] = 0

    result = adaptive_threshold(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert set(np.unique(result)).issubset({0, 255})


def test_adaptive_threshold_mean():

    image = np.full((50, 50), 255, dtype=np.uint8)
    image[15:35, 15:35] = 0

    result = adaptive_threshold(
        image,
        adaptive_method=cv2.ADAPTIVE_THRESH_MEAN_C,
    )

    assert result.shape == image.shape
    assert set(np.unique(result)).issubset({0, 255})


def test_adaptive_threshold_binary_inverse():

    image = np.full((50, 50), 255, dtype=np.uint8)

    result = adaptive_threshold(
        image,
        threshold_type=cv2.THRESH_BINARY_INV,
    )

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_adaptive_threshold_custom_parameters():

    image = np.random.default_rng(42).integers(
        0, 256, (50, 50), dtype=np.uint8
    )

    result = adaptive_threshold(
        image,
        max_value=200,
        block_size=15,
        c=5,
    )

    assert result.shape == image.shape
    assert set(np.unique(result)).issubset({0, 200})


@pytest.mark.parametrize("image", [None, np.array([], dtype=np.uint8)])
def test_adaptive_threshold_rejects_empty_image(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        adaptive_threshold(image)


def test_adaptive_threshold_rejects_color_image():

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Image must be single-channel"):
        adaptive_threshold(image)


@pytest.mark.parametrize("max_value", [-1, 256, "invalid", None])
def test_adaptive_threshold_rejects_invalid_max_value(max_value):

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="Max value must be between 0 and 255"):
        adaptive_threshold(image, max_value=max_value)


@pytest.mark.parametrize("method", [-1, 99])
def test_adaptive_threshold_rejects_invalid_method(method):

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="Unsupported adaptive method"):
        adaptive_threshold(image, adaptive_method=method)


@pytest.mark.parametrize("threshold_type", [cv2.THRESH_TRUNC, cv2.THRESH_TOZERO])
def test_adaptive_threshold_rejects_invalid_threshold_type(threshold_type):

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="Unsupported threshold type"):
        adaptive_threshold(image, threshold_type=threshold_type)


@pytest.mark.parametrize("block_size", [0, 2, 4, -3, 3.5, "invalid"])
def test_adaptive_threshold_rejects_invalid_block_size(block_size):

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(
        ValueError,
        match="Block size must be an odd integer greater than or equal to 3",
    ):
        adaptive_threshold(image, block_size=block_size)


@pytest.mark.parametrize("c", ["invalid", None])
def test_adaptive_threshold_rejects_invalid_c(c):

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="C must be a number"):
        adaptive_threshold(image, c=c)
def test_otsu_threshold():

    image = np.array(
        [[10, 20, 30, 200, 210, 220]],
        dtype=np.uint8,
    )

    threshold, result = otsu_threshold(image)

    assert threshold > 0
    assert result.dtype == np.uint8
    assert set(np.unique(result)).issubset({0, 255})


def test_otsu_threshold_binary_inverse():

    image = np.array(
        [[10, 20, 30, 200, 210, 220]],
        dtype=np.uint8,
    )

    threshold, result = otsu_threshold(
        image,
        threshold_type=cv2.THRESH_BINARY_INV,
    )

    assert threshold > 0
    assert set(np.unique(result)).issubset({0, 255})


def test_otsu_threshold_custom_max_value():

    image = np.array(
        [[10, 20, 30, 200, 210, 220]],
        dtype=np.uint8,
    )

    threshold, result = otsu_threshold(image, max_value=200)

    assert threshold > 0
    assert set(np.unique(result)).issubset({0, 200})


@pytest.mark.parametrize("image", [None, np.array([], dtype=np.uint8)])
def test_otsu_threshold_rejects_empty_image(image):

    with pytest.raises(ValueError, match="Image must not be empty"):
        otsu_threshold(image)


def test_otsu_threshold_rejects_color_image():

    image = create_blank_image(50, 50)

    with pytest.raises(ValueError, match="Image must be single-channel"):
        otsu_threshold(image)


@pytest.mark.parametrize("max_value", [-1, 256, "invalid", None])
def test_otsu_threshold_rejects_invalid_max_value(max_value):

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="Max value must be between 0 and 255"):
        otsu_threshold(image, max_value=max_value)


@pytest.mark.parametrize("threshold_type", [cv2.THRESH_TRUNC, cv2.THRESH_TOZERO])
def test_otsu_threshold_rejects_invalid_threshold_type(threshold_type):

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="Unsupported threshold type"):
        otsu_threshold(image, threshold_type=threshold_type)
def test_calculate_grayscale_histogram():

    image = np.array(
        [
            [0, 0, 127],
            [127, 255, 255],
        ],
        dtype=np.uint8,
    )

    histogram = calculate_grayscale_histogram(image)

    assert histogram.shape == (256,)
    assert histogram[0] == 2
    assert histogram[127] == 2
    assert histogram[255] == 2
    assert histogram.sum() == 6


def test_calculate_grayscale_histogram_rejects_empty_image():

    image = np.array([], dtype=np.uint8)

    with pytest.raises(ValueError, match="Image must not be empty"):
        calculate_grayscale_histogram(image)


def test_calculate_grayscale_histogram_rejects_color_image():

    image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="Image must be single-channel"):
        calculate_grayscale_histogram(image)
def test_calculate_color_histograms():

    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[:, :, 0] = 10
    image[:, :, 1] = 100
    image[:, :, 2] = 200

    blue, green, red = calculate_color_histograms(image)

    assert blue.shape == (256,)
    assert green.shape == (256,)
    assert red.shape == (256,)

    assert blue[10] == 4
    assert green[100] == 4
    assert red[200] == 4


def test_calculate_color_histograms_rejects_empty_image():

    image = np.array([], dtype=np.uint8)

    with pytest.raises(ValueError, match="Image must not be empty"):
        calculate_color_histograms(image)


def test_calculate_color_histograms_rejects_grayscale_image():

    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(
        ValueError,
        match="Image must have three color channels",
    ):
        calculate_color_histograms(image)
def test_equalize_histogram():

    image = np.array(
        [
            [50, 50, 50, 100],
            [50, 100, 100, 100],
            [100, 150, 150, 150],
            [150, 150, 200, 200],
        ],
        dtype=np.uint8,
    )

    result = equalize_histogram(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result.min() == 0
    assert result.max() == 255
    assert not np.array_equal(result, image)


def test_equalize_histogram_rejects_empty_image():

    image = np.array([], dtype=np.uint8)

    with pytest.raises(ValueError, match="Image must not be empty"):
        equalize_histogram(image)


def test_equalize_histogram_rejects_color_image():

    image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="Image must be single-channel"):
        equalize_histogram(image)
def test_detect_lines():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.line(image, (20, 100), (180, 100), (255, 255, 255), 2)

    lines = detect_lines(image, threshold=20, min_line_length=50)

    assert lines is not None
    assert lines.ndim == 2
    assert lines.shape[1] == 4


def test_detect_lines_no_lines():
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    assert detect_lines(image) is None


@pytest.mark.parametrize("image", [None, np.array([])])
def test_detect_lines_empty_image(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        detect_lines(image)


def test_detect_lines_grayscale_image():
    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError, match="3 color channels"):
        detect_lines(image)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rho": 0},
        {"theta": 0},
        {"threshold": 0},
        {"threshold": 1.5},
        {"min_line_length": -1},
        {"max_line_gap": -1},
    ],
)
def test_detect_lines_invalid_parameters(kwargs):
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        detect_lines(image, **kwargs)


def test_detect_circles():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(image, (100, 100), 40, (255, 255, 255), 2)

    circles = detect_circles(
        image,
        dp=1,
        min_distance=20,
        param1=100,
        param2=20,
        min_radius=30,
        max_radius=50,
    )

    assert circles is not None
    assert circles.ndim == 3
    assert circles.shape[2] == 3


def test_detect_circles_no_circles():
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    assert detect_circles(image) is None


@pytest.mark.parametrize("image", [None, np.array([])])
def test_detect_circles_empty_image(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        detect_circles(image)


def test_detect_circles_grayscale_image():
    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError, match="3 color channels"):
        detect_circles(image)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dp": 0},
        {"min_distance": 0},
        {"param1": 0},
        {"param2": 0},
        {"min_radius": -1},
        {"max_radius": -1},
        {"min_radius": 50, "max_radius": 30},
        {"min_radius": 1.5},
        {"max_radius": 1.5},
    ],
)
def test_detect_circles_invalid_parameters(kwargs):
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        detect_circles(image, **kwargs)

def test_translate_image():
    image = np.zeros((5, 5), dtype=np.uint8)
    image[1, 1] = 255

    result = translate_image(image, 2, 1)

    assert result.shape == image.shape
    assert result[2, 3] == 255
    assert np.count_nonzero(result) == 1


def test_translate_image_zero_offset():
    image = np.zeros((5, 5), dtype=np.uint8)
    image[2, 2] = 255

    result = translate_image(image, 0, 0)

    np.testing.assert_array_equal(result, image)


@pytest.mark.parametrize("x,y", [(1.5, 0), (0, 1.5), (True, 0), (0, False)])
def test_translate_image_invalid_offsets(x, y):
    image = np.zeros((5, 5), dtype=np.uint8)

    with pytest.raises(ValueError, match="Translation values must be integers"):
        translate_image(image, x, y)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_translate_image_empty(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        translate_image(image, 1, 1)


def test_rotate_image():
    image = np.zeros((5, 5), dtype=np.uint8)
    image[1, 2] = 255

    result = rotate_image(image, 90)

    assert result.shape == image.shape
    assert result[3, 1] == 255
    assert np.count_nonzero(result) == 1


def test_rotate_image_scale():
    image = np.zeros((5, 5), dtype=np.uint8)
    image[2, 2] = 255

    result = rotate_image(image, 45, scale=2.0)

    assert result.shape == image.shape
    assert result[2, 2] > 0


@pytest.mark.parametrize("angle", ["90", None, True])
def test_rotate_image_invalid_angle(angle):
    image = np.zeros((5, 5), dtype=np.uint8)

    with pytest.raises(ValueError, match="Angle must be numeric"):
        rotate_image(image, angle)


@pytest.mark.parametrize("scale", ["1", None, True])
def test_rotate_image_invalid_scale_type(scale):
    image = np.zeros((5, 5), dtype=np.uint8)

    with pytest.raises(ValueError, match="Scale must be numeric"):
        rotate_image(image, 90, scale)


@pytest.mark.parametrize("scale", [0, -1])
def test_rotate_image_nonpositive_scale(scale):
    image = np.zeros((5, 5), dtype=np.uint8)

    with pytest.raises(ValueError, match="Scale must be positive"):
        rotate_image(image, 90, scale)


@pytest.mark.parametrize("image", [None, np.array([])])
def test_rotate_image_empty(image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        rotate_image(image, 90)


def test_affine_transform():
    image = np.zeros((10, 10), dtype=np.uint8)
    image[1, 1] = 255
    src = np.float32([[0, 0], [9, 0], [0, 9]])
    dst = np.float32([[1, 1], [9, 1], [1, 9]])

    result = affine_transform(image, src, dst)

    assert result.shape == image.shape
    assert result[2, 2] == 195


def test_perspective_transform():
    image = np.zeros((10, 10), dtype=np.uint8)
    image[1, 1] = 255
    src = np.float32([[0, 0], [9, 0], [0, 9], [9, 9]])
    dst = np.float32([[1, 1], [8, 0], [0, 8], [9, 9]])

    result = perspective_transform(image, src, dst)

    assert result.shape == image.shape
    assert result[1, 2] == 24
    assert result[2, 1] == 24
    assert result[2, 2] == 18


@pytest.mark.parametrize(
    "function,points",
    [
        (affine_transform, np.zeros((2, 2))),
        (perspective_transform, np.zeros((3, 2))),
    ],
)
def test_geometric_transform_invalid_point_shape(function, points):
    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError):
        function(image, points, points)


@pytest.mark.parametrize(
    "function,points",
    [
        (affine_transform, np.zeros((3, 2))),
        (perspective_transform, np.zeros((4, 2))),
    ],
)
def test_geometric_transform_non_numeric_points(function, points):
    image = np.zeros((10, 10), dtype=np.uint8)
    invalid = [["x", "y"]] * len(points)

    with pytest.raises(ValueError, match="points must be numeric"):
        function(image, invalid, points)


@pytest.mark.parametrize(
    "function,count",
    [(affine_transform, 3), (perspective_transform, 4)],
)
def test_geometric_transform_non_finite_points(function, count):
    image = np.zeros((10, 10), dtype=np.uint8)
    points = np.zeros((count, 2), dtype=np.float32)
    points[0, 0] = np.inf

    with pytest.raises(ValueError, match="points must be finite"):
        function(image, points, points)


@pytest.mark.parametrize(
    "function",
    [affine_transform, perspective_transform],
)
@pytest.mark.parametrize("image", [None, np.array([])])
def test_geometric_transform_empty_image(function, image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        function(image, np.zeros((4, 2)), np.zeros((4, 2)))


@pytest.mark.parametrize(
    "function",
    [calculate_sobel_gradient, calculate_scharr_gradient],
)
def test_gradient_operators_detect_horizontal_intensity_change(function):
    image = np.zeros((20, 20), dtype=np.uint8)
    image[:, 10:] = 255
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    gradient_x, gradient_y = function(image)

    assert gradient_x.shape == (20, 20)
    assert gradient_y.shape == (20, 20)
    assert gradient_x.dtype == np.float64
    assert np.max(np.abs(gradient_x)) > 0
    assert np.max(np.abs(gradient_y)) == 0


def test_calculate_laplacian_detects_edges():
    image = np.zeros((20, 20), dtype=np.uint8)
    image[:, 10:] = 255
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    result = calculate_laplacian(image)

    assert result.shape == (20, 20)
    assert result.dtype == np.float64
    assert np.max(np.abs(result)) > 0


@pytest.mark.parametrize(
    "function",
    [
        calculate_sobel_gradient,
        calculate_scharr_gradient,
        calculate_laplacian,
    ],
)
@pytest.mark.parametrize("image", [None, np.array([])])
def test_gradient_operators_reject_empty_images(function, image):
    with pytest.raises(ValueError, match="Image must not be empty"):
        function(image)


@pytest.mark.parametrize(
    "function",
    [
        calculate_sobel_gradient,
        calculate_scharr_gradient,
        calculate_laplacian,
    ],
)
def test_gradient_operators_reject_grayscale_input(function):
    with pytest.raises(ValueError, match="3 color channels"):
        function(np.zeros((10, 10), dtype=np.uint8))


@pytest.mark.parametrize(
    "function",
    [calculate_sobel_gradient, calculate_laplacian],
)
@pytest.mark.parametrize("kernel_size", [0, -1, 2, 4, True, 3.5])
def test_gradient_operators_reject_invalid_kernel_size(function, kernel_size):
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="positive odd integer"):
        function(image, kernel_size)


def test_build_gaussian_pyramid():
    image = np.zeros((64, 80, 3), dtype=np.uint8)
    pyramid = build_gaussian_pyramid(image, levels=3)
    assert [item.shape[:2] for item in pyramid] == [
        (64, 80), (32, 40), (16, 20), (8, 10)
    ]
    assert len(pyramid) == 4


def test_build_laplacian_pyramid():
    image = np.random.default_rng(42).integers(
        0, 256, (64, 80, 3), dtype=np.uint8
    )
    pyramid = build_laplacian_pyramid(image, levels=3)
    assert len(pyramid) == 4
    assert pyramid[0].shape == image.shape
    assert pyramid[0].dtype == np.float32
    assert pyramid[-1].shape == (8, 10, 3)


@pytest.mark.parametrize(
    "function",
    [build_gaussian_pyramid, build_laplacian_pyramid],
)
def test_pyramids_reject_empty_image(function):
    with pytest.raises(ValueError, match="must not be empty"):
        function(np.empty((0, 0, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    "function",
    [build_gaussian_pyramid, build_laplacian_pyramid],
)
def test_pyramids_reject_grayscale_image(function):
    with pytest.raises(ValueError, match="3 color channels"):
        function(np.zeros((32, 32), dtype=np.uint8))


@pytest.mark.parametrize("levels", [0, -1, True, 2.5])
@pytest.mark.parametrize(
    "function",
    [build_gaussian_pyramid, build_laplacian_pyramid],
)
def test_pyramids_reject_invalid_levels(function, levels):
    with pytest.raises(ValueError, match="positive integer"):
        function(np.zeros((32, 32, 3), dtype=np.uint8), levels)


def test_match_template_finds_exact_location():
    image = np.zeros((80, 100), dtype=np.uint8)
    template = np.arange(100, dtype=np.uint8).reshape(10, 10)
    image[25:35, 40:50] = template

    location, score = match_template(image, template)
    assert location == (40, 25)
    assert score == pytest.approx(1.0)


def test_match_template_sqdiff_finds_exact_location():
    image = np.zeros((80, 100), dtype=np.uint8)
    template = np.arange(100, dtype=np.uint8).reshape(10, 10)
    image[25:35, 40:50] = template

    location, score = match_template(image, template, cv2.TM_SQDIFF)
    assert location == (40, 25)
    assert score < 1.0


@pytest.mark.parametrize(
    "image,template",
    [
        (None, np.zeros((2, 2), dtype=np.uint8)),
        (np.empty((0, 0), dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8)),
        (np.zeros((5, 5), dtype=np.uint8), None),
        (np.zeros((5, 5), dtype=np.uint8), np.empty((0, 0), dtype=np.uint8)),
    ],
)
def test_match_template_rejects_empty_inputs(image, template):
    with pytest.raises(ValueError):
        match_template(image, template)


@pytest.mark.parametrize(
    "image,template",
    [
        (np.zeros((10, 10), dtype=np.uint8), np.zeros((2, 2, 3), dtype=np.uint8)),
        (np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((2, 2, 1), dtype=np.uint8)),
        (np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((11, 2, 3), dtype=np.uint8)),
        (np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((2, 11, 3), dtype=np.uint8)),
        (np.zeros((10,), dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8)),
        (np.zeros((10, 10), dtype=np.uint8), np.zeros((2, 2, 2, 2), dtype=np.uint8)),
    ],
)
def test_match_template_rejects_incompatible_inputs(image, template):
    with pytest.raises(ValueError):
        match_template(image, template)


def test_match_template_rejects_unsupported_method():
    image = np.zeros((20, 20), dtype=np.uint8)
    template = np.zeros((5, 5), dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported"):
        match_template(image, template, method=999)
