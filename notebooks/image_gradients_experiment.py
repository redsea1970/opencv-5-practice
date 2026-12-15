"""Educational comparison of Sobel, Scharr and Laplacian operators."""

from pathlib import Path

import cv2
import numpy as np

from opencv_practice.image_utils import (
    calculate_laplacian,
    calculate_scharr_gradient,
    calculate_sobel_gradient,
)

image_path = Path("data/real_world/objects/objects_strawberries.jpg")
output_dir = Path("outputs/image_gradients")
output_dir.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(f"Could not read image: {image_path}")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

sobel_x, sobel_y = calculate_sobel_gradient(image)
scharr_x, scharr_y = calculate_scharr_gradient(image)
laplacian = calculate_laplacian(image)

def magnitude(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.magnitude(x.astype(np.float32), y.astype(np.float32))


outputs = {
    "original.jpg": image,
    "grayscale.jpg": gray,
    "sobel_x.jpg": cv2.convertScaleAbs(sobel_x),
    "sobel_y.jpg": cv2.convertScaleAbs(sobel_y),
    "sobel_magnitude.jpg": cv2.convertScaleAbs(magnitude(sobel_x, sobel_y)),
    "scharr_x.jpg": cv2.convertScaleAbs(scharr_x),
    "scharr_y.jpg": cv2.convertScaleAbs(scharr_y),
    "scharr_magnitude.jpg": cv2.convertScaleAbs(magnitude(scharr_x, scharr_y)),
    "laplacian.jpg": cv2.convertScaleAbs(laplacian),
}

for filename, result in outputs.items():
    if not cv2.imwrite(str(output_dir / filename), result):
        raise RuntimeError(f"Could not save {filename}")

print(f"Input: {image_path}")
print(f"Original dimensions: {image.shape[1]}x{image.shape[0]}")
print(f"Saved {len(outputs)} images to: {output_dir}")
