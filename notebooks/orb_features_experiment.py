"""Visual experiment with ORB feature detection and matching."""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from opencv_practice.feature_utils import (
    detect_orb_features,
    draw_orb_features,
    match_orb_features,
)
from opencv_practice.image_utils import load_image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "real_world"
OUTPUT = ROOT / "outputs" / "orb_features_comparison.png"

IMAGE_PATHS = [
    DATA / "landscape" / "landscape_iceland.jpg",
    DATA / "vehicles" / "vehicle_izh_truck_01.jpg",
]


def main() -> None:
    """Run ORB detection and feature matching experiment."""
    image1, image2 = [load_image(str(path)) for path in IMAGE_PATHS]

    keypoints1, descriptors1 = detect_orb_features(image1)
    keypoints2, descriptors2 = detect_orb_features(image2)

    features1 = draw_orb_features(image1, keypoints1)
    features2 = draw_orb_features(image2, keypoints2)

    matches = match_orb_features(
        descriptors1,
        descriptors2,
        max_distance=60,
    )

    matched_image = cv2.drawMatches(
        image1,
        keypoints1,
        image2,
        keypoints2,
        matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    figure, axes = plt.subplots(1, 3, figsize=(20, 7))

    axes[0].imshow(cv2.cvtColor(features1, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Iceland: {len(keypoints1)} keypoints")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(features2, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Truck: {len(keypoints2)} keypoints")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(matched_image, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"ORB matches: {len(matches)}")
    axes[2].axis("off")

    figure.suptitle("ORB Feature Detection and Matching", fontsize=16)
    figure.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=150, bbox_inches="tight")
    plt.close(figure)

    print(f"Iceland keypoints: {len(keypoints1)}")
    print(f"Truck keypoints: {len(keypoints2)}")
    print(f"Matched features: {len(matches)}")
    print(f"Saved visualization: {OUTPUT}")


if __name__ == "__main__":
    main()
