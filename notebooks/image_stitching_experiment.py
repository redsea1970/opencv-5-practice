"""Visual experiment with OpenCV image stitching."""

from pathlib import Path

import cv2

from opencv_practice.image_utils import load_image
from opencv_practice.panorama_utils import stitch_images


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "real_world" / "vehicles"
OUTPUT = ROOT / "outputs" / "vehicle_panorama.jpg"

IMAGE_PATHS = [
    DATA / "vehicle_izh_truck_01.jpg",
    DATA / "vehicle_izh_truck_02.jpg",
]

MAX_IMAGE_SIZE = 1600


def resize_for_stitching(image):
    """Resize image while preserving its aspect ratio."""
    height, width = image.shape[:2]
    scale = min(1.0, MAX_IMAGE_SIZE / max(height, width))

    if scale == 1.0:
        return image

    return cv2.resize(
        image,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA,
    )


def main() -> None:
    """Create and save a panorama from vehicle images."""
    images = [
        resize_for_stitching(load_image(str(path)))
        for path in IMAGE_PATHS
    ]

    print(f"Input images: {len(images)}")

    for index, image in enumerate(images, start=1):
        print(f"Image {index} dimensions: {image.shape}")

    panorama = stitch_images(images)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(OUTPUT), panorama):
        raise OSError(f"Could not save panorama: {OUTPUT}")

    print(f"Panorama dimensions: {panorama.shape}")
    print(f"Saved panorama: {OUTPUT}")


if __name__ == "__main__":
    main()