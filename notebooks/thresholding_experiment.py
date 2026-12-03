"""Image thresholding methods comparison experiment."""

from pathlib import Path

import cv2
import numpy as np

from opencv_practice.image_utils import (
    adaptive_threshold,
    binary_threshold,
    convert_to_grayscale,
    otsu_threshold,
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

image = cv2.imread("data/sample.png")

if image is None:
    raise FileNotFoundError("Unable to load data/sample.png")

gray = convert_to_grayscale(image)

# Global binary thresholding
binary = binary_threshold(gray, threshold=127)

# Adaptive thresholding using mean
adaptive_mean = adaptive_threshold(
    gray,
    adaptive_method=cv2.ADAPTIVE_THRESH_MEAN_C,
    block_size=11,
    c=2,
)

# Adaptive thresholding using Gaussian
adaptive_gaussian = adaptive_threshold(
    gray,
    adaptive_method=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    block_size=11,
    c=2,
)

# Otsu automatic thresholding
otsu_value, otsu = otsu_threshold(gray)

print(f"Image shape: {image.shape}")
print(f"Otsu threshold: {otsu_value:.1f}")

images = [
    ("Original", gray),
    ("Binary", binary),
    ("Adaptive Mean", adaptive_mean),
    ("Adaptive Gaussian", adaptive_gaussian),
    ("Otsu", otsu),
]

panels = []

for title, result in images:
    panel = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    cv2.putText(
        panel,
        title,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
    )

    panels.append(panel)

comparison = np.hstack(panels)

output_path = OUTPUT_DIR / "thresholding_comparison.png"

if not cv2.imwrite(str(output_path), comparison):
    raise RuntimeError(f"Unable to save image: {output_path}")

print(f"Saved visualization: {output_path}")