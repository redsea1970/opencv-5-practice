from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from opencv_practice.image_utils import detect_circles, detect_lines


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "real_world"
OUTPUT = ROOT / "outputs" / "hough_comparison.png"

IMAGE_PATHS = [
    DATASET / "landscape" / "landscape_iceland.jpg",
    DATASET / "objects" / "objects_fleamarket.jpg",
    DATASET / "vehicles" / "vehicle_izh_truck_01.jpg",
    DATASET / "objects" / "objects_strawberries.jpg",
]


def main():
    fig, axes = plt.subplots(4, 3, figsize=(18, 20))
    max_size = 800

    for row, image_path in enumerate(IMAGE_PATHS):
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(f"Unable to load image: {image_path}")

        h, w = image.shape[:2]
        scale = min(max_size / max(h, w), 1.0)
        if scale < 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        print(f"Processing {image_path.name}...", flush=True)
        lines = detect_lines(image, threshold=100, min_line_length=80, max_line_gap=15)
        circles = detect_circles(image, dp=1.5, min_distance=35, param1=120, param2=50, min_radius=8, max_radius=100)

        lines_image = image.copy()
        circles_image = image.copy()

        line_count = 0 if lines is None else len(lines)
        circle_count = 0 if circles is None else circles.shape[1]

        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                cv2.line(
                    lines_image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

        if circles is not None:
            for x, y, radius in circles[0].astype(int):
                cv2.circle(
                    circles_image,
                    (x, y),
                    radius,
                    (0, 255, 0),
                    2,
                )

        images = [image, lines_image, circles_image]
        titles = [
            image_path.name,
            f"Lines: {line_count}",
            f"Circles: {circle_count}",
        ]

        for column, (result, title) in enumerate(zip(images, titles)):
            axes[row, column].imshow(
                cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            )
            axes[row, column].set_title(title)
            axes[row, column].axis("off")

        print(
            f"{image_path.name}: "
            f"{line_count} lines, {circle_count} circles"
        )

    fig.suptitle("Hough Transform — Real-World Images", fontsize=18)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"\nComparison saved to: {OUTPUT}")


if __name__ == "__main__":
    main()