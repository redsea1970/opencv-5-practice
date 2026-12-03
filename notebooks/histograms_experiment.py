from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from opencv_practice.image_utils import (
    calculate_color_histograms,
    calculate_grayscale_histogram,
    equalize_histogram,
    load_image,
)


ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = ROOT / "data" / "sample.png"
OUTPUT_PATH = ROOT / "outputs" / "histograms_comparison.png"


def main() -> None:
    image = load_image(str(IMAGE_PATH))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized = equalize_histogram(gray)

    gray_hist = calculate_grayscale_histogram(gray)
    equalized_hist = calculate_grayscale_histogram(equalized)
    blue_hist, green_hist, red_hist = calculate_color_histograms(image)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title("Original Grayscale")
    axes[0, 0].axis("off")

    axes[0, 1].plot(gray_hist)
    axes[0, 1].set_title("Grayscale Histogram")
    axes[0, 1].set_xlim(0, 255)
    axes[0, 1].set_xlabel("Pixel Intensity")
    axes[0, 1].set_ylabel("Pixel Count")
    axes[0, 1].grid(alpha=0.3)

    axes[0, 2].imshow(equalized, cmap="gray")
    axes[0, 2].set_title("Histogram Equalization")
    axes[0, 2].axis("off")

    axes[1, 0].plot(equalized_hist)
    axes[1, 0].set_title("Equalized Histogram")
    axes[1, 0].set_xlim(0, 255)
    axes[1, 0].set_xlabel("Pixel Intensity")
    axes[1, 0].set_ylabel("Pixel Count")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(blue_hist, label="Blue")
    axes[1, 1].plot(green_hist, label="Green")
    axes[1, 1].plot(red_hist, label="Red")
    axes[1, 1].set_title("Color Histograms (BGR)")
    axes[1, 1].set_xlim(0, 255)
    axes[1, 1].set_xlabel("Pixel Intensity")
    axes[1, 1].set_ylabel("Pixel Count")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    axes[1, 2].axis("off")
    axes[1, 2].text(
        0.05,
        0.8,
        f"Image size: {image.shape[1]} x {image.shape[0]}\n"
        f"Grayscale pixels: {gray.size}\n"
        f"Histogram bins: {len(gray_hist)}\n"
        f"Equalized range: {equalized.min()}-{equalized.max()}",
        fontsize=12,
        verticalalignment="top",
    )
    axes[1, 2].set_title("Statistics")

    fig.suptitle("OpenCV: Image Histogram Analysis", fontsize=16)
    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Original grayscale histogram bins: {len(gray_hist)}")
    print(f"Equalized histogram bins: {len(equalized_hist)}")
    print(f"Color histogram bins per channel: {len(blue_hist)}")
    print(f"Equalized intensity range: {equalized.min()}-{equalized.max()}")
    print(f"Saved visualization: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()