"""Educational demonstration of geometric image transformations."""

from pathlib import Path

import cv2
import numpy as np

from opencv_practice.image_utils import (
    affine_transform,
    perspective_transform,
    resize_image,
    rotate_image,
    translate_image,
)

image_path = Path("data/real_world/objects/objects_strawberries.jpg")
output_dir = Path("outputs/geometric_transformations")
output_dir.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(f"Could not read image: {image_path}")

height, width = image.shape[:2]

resized = resize_image(image, width // 2, height // 2)
translated = translate_image(image, width // 10, height // 10)
rotated = rotate_image(image, 15, 1.0)

src_affine = np.float32([
    [0, 0],
    [width - 1, 0],
    [0, height - 1],
])
dst_affine = np.float32([
    [width * 0.05, height * 0.10],
    [width * 0.90, height * 0.05],
    [width * 0.10, height * 0.90],
])
affine = affine_transform(image, src_affine, dst_affine)

src_perspective = np.float32([
    [0, 0],
    [width - 1, 0],
    [0, height - 1],
    [width - 1, height - 1],
])
dst_perspective = np.float32([
    [width * 0.10, height * 0.05],
    [width * 0.90, height * 0.10],
    [width * 0.05, height * 0.90],
    [width * 0.95, height * 0.95],
])
perspective = perspective_transform(
    image,
    src_perspective,
    dst_perspective,
)

outputs = {
    "original.jpg": image,
    "resized.jpg": resized,
    "translated.jpg": translated,
    "rotated.jpg": rotated,
    "affine.jpg": affine,
    "perspective.jpg": perspective,
}

for filename, result in outputs.items():
    if not cv2.imwrite(str(output_dir / filename), result):
        raise RuntimeError(f"Could not save {filename}")

print(f"Input: {image_path}")
print(f"Original dimensions: {width}x{height}")
print(f"Saved {len(outputs)} images to: {output_dir}")
