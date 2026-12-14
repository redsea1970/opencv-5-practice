"""Reproducible two-view geometry experiment on real vehicle images."""

from pathlib import Path

import cv2
import numpy as np


IMAGE_1 = Path("data/real_world/vehicles/vehicle_izh_truck_01.jpg")
IMAGE_2 = Path("data/real_world/vehicles/vehicle_izh_truck_02.jpg")
OUTPUT = Path("outputs/vehicle_essential_matches.png")

FOCAL_LENGTH = 520.0  # Provisional value; camera is not calibrated.
RANDOM_SEED = 42


def main() -> None:
    cv2.setRNGSeed(RANDOM_SEED)

    image1 = cv2.imread(str(IMAGE_1), cv2.IMREAD_GRAYSCALE)
    image2 = cv2.imread(str(IMAGE_2), cv2.IMREAD_GRAYSCALE)

    if image1 is None or image2 is None:
        raise FileNotFoundError("Could not read one or both input images.")

    if image1.shape != image2.shape:
        raise ValueError("Input images must have identical dimensions.")

    height, width = image1.shape
    camera_matrix = np.array(
        [
            [FOCAL_LENGTH, 0.0, width / 2],
            [0.0, FOCAL_LENGTH, height / 2],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    orb = cv2.ORB_create(nfeatures=3000)
    keypoints1, descriptors1 = orb.detectAndCompute(image1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(image2, None)

    if descriptors1 is None or descriptors2 is None:
        raise RuntimeError("ORB did not find descriptors.")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn_matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
    good_matches = [
        first
        for first, second in knn_matches
        if first.distance < 0.75 * second.distance
    ]

    if len(good_matches) < 5:
        raise RuntimeError("Not enough matches for Essential Matrix.")

    points1 = np.float64(
        [keypoints1[match.queryIdx].pt for match in good_matches]
    )
    points2 = np.float64(
        [keypoints2[match.trainIdx].pt for match in good_matches]
    )

    essential, mask = cv2.findEssentialMat(
        points1,
        points2,
        camera_matrix,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )

    if essential is None or mask is None:
        raise RuntimeError("Essential Matrix estimation failed.")

    inlier_mask = mask.ravel().astype(bool)
    inlier_points1 = points1[inlier_mask]
    inlier_points2 = points2[inlier_mask]
    inlier_matches = [
        match
        for match, is_inlier in zip(good_matches, inlier_mask)
        if is_inlier
    ]

    fundamental = (
        np.linalg.inv(camera_matrix).T
        @ essential[:3]
        @ np.linalg.inv(camera_matrix)
    )

    homogeneous1 = np.column_stack(
        (inlier_points1, np.ones(len(inlier_points1)))
    )
    homogeneous2 = np.column_stack(
        (inlier_points2, np.ones(len(inlier_points2)))
    )

    fx1 = (fundamental @ homogeneous1.T).T
    ftx2 = (fundamental.T @ homogeneous2.T).T
    numerator = np.sum(homogeneous2 * fx1, axis=1) ** 2
    denominator = (
        fx1[:, 0] ** 2
        + fx1[:, 1] ** 2
        + ftx2[:, 0] ** 2
        + ftx2[:, 1] ** 2
    )
    sampson_error = numerator / np.maximum(denominator, 1e-12)

    cell_x = np.clip(
        (inlier_points1[:, 0] / width * 4).astype(int), 0, 3
    )
    cell_y = np.clip(
        (inlier_points1[:, 1] / height * 4).astype(int), 0, 3
    )
    occupied_cells = len(set(zip(cell_x, cell_y)))

    displacement = np.linalg.norm(
        inlier_points2 - inlier_points1, axis=1
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    color1 = cv2.imread(str(IMAGE_1))
    color2 = cv2.imread(str(IMAGE_2))
    visualization = cv2.drawMatches(
        color1,
        keypoints1,
        color2,
        keypoints2,
        inlier_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    max_visualization_width = 3600
    if visualization.shape[1] > max_visualization_width:
        scale = max_visualization_width / visualization.shape[1]
        visualization = cv2.resize(
            visualization,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    if not cv2.imwrite(str(OUTPUT), visualization):
        raise RuntimeError(f"Could not save {OUTPUT}")

    print("=== Two-view geometry experiment ===")
    print("Random seed:", RANDOM_SEED)
    print("Camera calibration: provisional, not measured")
    print("Image size:", width, "x", height)
    print("Keypoints:", len(keypoints1), len(keypoints2))
    print("Good matches:", len(good_matches))
    print("RANSAC inliers:", len(inlier_matches))
    print("Inlier ratio:", round(len(inlier_matches) / len(good_matches), 4))
    print("Occupied grid cells (4x4):", occupied_cells, "/ 16")
    print("Median Sampson error:", round(float(np.median(sampson_error)), 4))
    print("Mean Sampson error:", round(float(np.mean(sampson_error)), 4))
    print(
        "Median displacement (px):",
        round(float(np.median(displacement)), 2),
    )
    print("Visualization:", OUTPUT)


if __name__ == "__main__":
    main()
