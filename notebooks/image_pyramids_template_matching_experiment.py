"""Educational experiment with image pyramids and template matching."""

from pathlib import Path

import cv2
import numpy as np

from opencv_practice.image_utils import (
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    match_template,
)

image_path = Path("data/real_world/objects/objects_strawberries.jpg")
output_dir = Path("outputs/image_pyramids_template_matching")
output_dir.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(f"Could not read image: {image_path}")

image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)

gaussian = build_gaussian_pyramid(image, levels=3)
laplacian = build_laplacian_pyramid(image, levels=3)

template = image[150:250, 200:300].copy()
location, score = match_template(image, template)

matching_result = image.copy()
height, width = template.shape[:2]
cv2.rectangle(
    matching_result,
    location,
    (location[0] + width, location[1] + height),
    (0, 255, 0),
    2,
)

outputs = {
    "original.jpg": image,
    "gaussian_level_1.jpg": gaussian[1],
    "gaussian_level_2.jpg": gaussian[2],
    "gaussian_level_3.jpg": gaussian[3],
    "laplacian_level_1.jpg": cv2.convertScaleAbs(laplacian[0]),
    "laplacian_level_2.jpg": cv2.convertScaleAbs(laplacian[1]),
    "laplacian_level_3.jpg": cv2.convertScaleAbs(laplacian[2]),
    "laplacian_coarsest.jpg": laplacian[3],
    "template.jpg": template,
    "template_matching.jpg": matching_result,
}

for filename, result in outputs.items():
    if not cv2.imwrite(str(output_dir / filename), result):
        raise RuntimeError(f"Could not save {filename}")

print(f"Input: {image_path}")
print(f"Resized dimensions: {image.shape[1]}x{image.shape[0]}")
print(f"Gaussian levels: {len(gaussian)}")
print(f"Laplacian levels: {len(laplacian)}")
print(f"Template location: {location}")
print(f"Template matching score: {score:.6f}")
print(f"Saved {len(outputs)} images to: {output_dir}")
