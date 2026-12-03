"""Contour detection and geometric analysis experiment."""

from pathlib import Path

import cv2
import numpy as np

from opencv_practice.image_utils import (
    approximate_contour,
    contour_area,
    contour_perimeter,
    convex_hull,
    draw_contours,
    find_contours,
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

image = np.zeros((500, 900, 3), dtype=np.uint8)
gray = np.zeros((500, 900), dtype=np.uint8)

# Rectangle
cv2.rectangle(gray, (50, 80), (200, 230), 255, -1)

# Circle
cv2.circle(gray, (400, 155), 75, 255, -1)

# Triangle
triangle = np.array(
    [[600, 230], [680, 70], [760, 230]],
    dtype=np.int32,
)
cv2.fillPoly(gray, [triangle], 255)

# Star
star = np.array(
    [
        [450, 350], [470, 390], [515, 395],
        [480, 425], [490, 470], [450, 445],
        [410, 470], [420, 425], [385, 395],
        [430, 390],
    ],
    dtype=np.int32,
)
cv2.fillPoly(gray, [star], 255)

# Concave shape
concave = np.array(
    [
        [650, 330], [780, 330], [780, 370],
        [720, 370], [720, 450], [650, 450],
    ],
    dtype=np.int32,
)
cv2.fillPoly(gray, [concave], 255)

contours, _ = find_contours(gray)

result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
hull_image = result.copy()

print(f"Detected objects: {len(contours)}")
print("-" * 65)

for index, contour in enumerate(contours, start=1):
    area = contour_area(contour)
    perimeter = contour_perimeter(contour)
    approximation = approximate_contour(contour)
    hull = convex_hull(contour)

    cv2.drawContours(result, [contour], -1, (0, 255, 0), 2)
    cv2.drawContours(hull_image, [hull], -1, (255, 0, 0), 2)

    x, y, width, height = cv2.boundingRect(contour)

    print(
        f"Object {index}: "
        f"area={area:.1f}, "
        f"perimeter={perimeter:.1f}, "
        f"vertices={len(approximation)}, "
        f"bbox={width}x{height}"
    )

    cv2.putText(
        result,
        str(index),
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

comparison = np.hstack((result, hull_image))

output_path = OUTPUT_DIR / "contours_comparison.png"

if not cv2.imwrite(str(output_path), comparison):
    raise RuntimeError(f"Unable to save image: {output_path}")

print("-" * 65)
print(f"Saved visualization: {output_path}")
print(f"Image shape: {comparison.shape}")