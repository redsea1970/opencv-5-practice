"""Educational comparison of HSV and LAB color spaces."""

from pathlib import Path

import cv2
import numpy as np

from opencv_practice.image_utils import (
    convert_to_hsv,
    convert_to_lab,
    segment_color_hsv,
)

image_path = Path("data/real_world/objects/objects_strawberries.jpg")
output_dir = Path("outputs/color_spaces")
output_dir.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(f"Could not read image: {image_path}")

hsv = convert_to_hsv(image)
lab = convert_to_lab(image)

# Red wraps around the hue boundary in OpenCV's HSV representation.
red_low = segment_color_hsv(image, (0, 70, 40), (10, 255, 255))
red_high = segment_color_hsv(image, (170, 70, 40), (179, 255, 255))
red_mask = cv2.bitwise_or(red_low, red_high)

segmented = cv2.bitwise_and(image, image, mask=red_mask)

outputs = {
    "original.jpg": image,
    "hsv_hue.png": hsv[:, :, 0],
    "hsv_saturation.png": hsv[:, :, 1],
    "hsv_value.png": hsv[:, :, 2],
    "lab_lightness.png": lab[:, :, 0],
    "lab_a.png": lab[:, :, 1],
    "lab_b.png": lab[:, :, 2],
    "red_mask.png": red_mask,
    "red_segmented.jpg": segmented,
}

for filename, result in outputs.items():
    if not cv2.imwrite(str(output_dir / filename), result):
        raise RuntimeError(f"Could not save {filename}")

selected = np.count_nonzero(red_mask)
total = red_mask.size

print(f"Input: {image_path}")
print(f"Image dimensions: {image.shape[1]}x{image.shape[0]}")
print(f"Red pixels selected: {selected} ({selected / total:.1%})")
print(f"Saved {len(outputs)} result images to: {output_dir}")
