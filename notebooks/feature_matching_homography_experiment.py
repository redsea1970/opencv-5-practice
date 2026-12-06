"""Visual experiment with ORB matching and homography estimation."""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from opencv_practice.feature_utils import (
    detect_orb_features,
    find_homography,
    match_orb_features_knn,
)
from opencv_practice.image_utils import load_image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "real_world" / "vehicles"

IMAGE1_PATH = DATA / "vehicle_izh_truck_01.jpg"
IMAGE2_PATH = DATA / "vehicle_izh_truck_02.jpg"

OUTPUT = ROOT / "outputs" / "feature_matching_homography.png"

MAX_IMAGE_SIZE = 1200


def resize_for_experiment(image: np.ndarray) -> np.ndarray:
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
    """Run feature matching and homography experiment."""
    image1 = resize_for_experiment(load_image(str(IMAGE1_PATH)))
    image2 = resize_for_experiment(load_image(str(IMAGE2_PATH)))

    keypoints1, descriptors1 = detect_orb_features(
        image1,
        n_features=1500,
    )
    keypoints2, descriptors2 = detect_orb_features(
        image2,
        n_features=1500,
    )

    matches = match_orb_features_knn(
        descriptors1,
        descriptors2,
        ratio=0.75,
    )

    homography, mask = find_homography(
        keypoints1,
        keypoints2,
        matches,
        ransac_reproj_threshold=5.0,
    )

    inliers = int(mask.sum()) if mask is not None else 0

    result_image = image2.copy()

    if homography is not None:
        height, width = image1.shape[:2]

        corners = np.float32(
            [
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1],
            ]
        ).reshape(-1, 1, 2)

        projected_corners = cv2.perspectiveTransform(
            corners,
            homography,
        )

        cv2.polylines(
            result_image,
            [np.int32(projected_corners)],
            True,
            (0, 255, 0),
            4,
        )

    matches_mask = (
        mask.ravel().astype(int).tolist()
        if mask is not None
        else None
    )

    matched_image = cv2.drawMatches(
        image1,
        keypoints1,
        image2,
        keypoints2,
        matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=None,
        matchesMask=matches_mask,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    figure, axes = plt.subplots(1, 3, figsize=(22, 8))

    axes[0].imshow(cv2.cvtColor(image1, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Reference: {len(keypoints1)} keypoints")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Projected image region")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(matched_image, cv2.COLOR_BGR2RGB))
    axes[2].set_title(
        f"KNN matches: {len(matches)}, RANSAC inliers: {inliers}"
    )
    axes[2].axis("off")

    figure.suptitle(
        "ORB Feature Matching and Homography Estimation",
        fontsize=16,
    )
    figure.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=150, bbox_inches="tight")
    plt.close(figure)

    print(f"Image 1 keypoints: {len(keypoints1)}")
    print(f"Image 2 keypoints: {len(keypoints2)}")
    print(f"KNN matches after ratio test: {len(matches)}")
    print(f"RANSAC inliers: {inliers}")

    if homography is not None:
        print("Homography estimation: successful")
    else:
        print("Homography estimation: failed")

    print(f"Saved visualization: {OUTPUT}")


if __name__ == "__main__":
    main()