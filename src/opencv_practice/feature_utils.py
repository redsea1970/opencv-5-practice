"""Feature detection and matching utilities using ORB."""

from collections.abc import Sequence

import cv2
import numpy as np


def detect_orb_features(
    image: np.ndarray,
    n_features: int = 500,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Detect ORB keypoints and compute their descriptors."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if (
        not isinstance(n_features, int)
        or isinstance(n_features, bool)
        or n_features <= 0
    ):
        raise ValueError("Number of features must be a positive integer")

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=n_features)

    keypoints, descriptors = orb.detectAndCompute(grayscale, None)

    keypoints = list(keypoints[:n_features])

    if descriptors is not None:
        descriptors = descriptors[:n_features]

    return keypoints, descriptors


def draw_orb_features(
    image: np.ndarray,
    keypoints: Sequence[cv2.KeyPoint],
) -> np.ndarray:
    """Draw ORB keypoints on a copy of the input image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have 3 color channels")

    if not isinstance(keypoints, (list, tuple)):
        raise ValueError("Keypoints must be provided as a list or tuple")

    return cv2.drawKeypoints(
        image,
        list(keypoints),
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )


def match_orb_features(
    descriptors1: np.ndarray | None,
    descriptors2: np.ndarray | None,
    max_distance: float = 60.0,
) -> list[cv2.DMatch]:
    """Match ORB descriptors using Hamming distance."""
    if (
        not isinstance(max_distance, (int, float))
        or isinstance(max_distance, bool)
        or not np.isfinite(max_distance)
        or max_distance <= 0
    ):
        raise ValueError("Maximum distance must be a positive number")

    if descriptors1 is None or descriptors2 is None:
        return []

    if descriptors1.ndim != 2 or descriptors2.ndim != 2:
        raise ValueError("Descriptors must be two-dimensional arrays")

    if descriptors1.shape[1] != 32 or descriptors2.shape[1] != 32:
        raise ValueError("ORB descriptors must contain 32 columns")

    if descriptors1.dtype != np.uint8 or descriptors2.dtype != np.uint8:
        raise ValueError("ORB descriptors must have uint8 dtype")

    if descriptors1.shape[0] == 0 or descriptors2.shape[0] == 0:
        return []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(descriptors1, descriptors2)

    return sorted(
        [
            match
            for match in matches
            if match.distance <= max_distance
        ],
        key=lambda match: match.distance,
    )
def match_orb_features_knn(
    descriptors1: np.ndarray | None,
    descriptors2: np.ndarray | None,
    ratio: float = 0.75,
) -> list[cv2.DMatch]:
    """Match ORB descriptors using KNN and Lowe's ratio test."""
    if (
        not isinstance(ratio, (int, float))
        or isinstance(ratio, bool)
        or not np.isfinite(ratio)
        or not 0 < ratio < 1
    ):
        raise ValueError("Ratio must be a number between 0 and 1")

    if descriptors1 is None or descriptors2 is None:
        return []

    if descriptors1.ndim != 2 or descriptors2.ndim != 2:
        raise ValueError("Descriptors must be two-dimensional arrays")

    if descriptors1.shape[1] != 32 or descriptors2.shape[1] != 32:
        raise ValueError("ORB descriptors must contain 32 columns")

    if descriptors1.dtype != np.uint8 or descriptors2.dtype != np.uint8:
        raise ValueError("ORB descriptors must have uint8 dtype")

    if descriptors1.shape[0] == 0 or descriptors2.shape[0] < 2:
        return []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn_matches = matcher.knnMatch(descriptors1, descriptors2, k=2)

    good_matches = [
        first
        for pair in knn_matches
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < ratio * second.distance
    ]

    return sorted(good_matches, key=lambda match: match.distance)


def find_homography(
    keypoints1: Sequence[cv2.KeyPoint],
    keypoints2: Sequence[cv2.KeyPoint],
    matches: Sequence[cv2.DMatch],
    ransac_reproj_threshold: float = 5.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Estimate homography using matched keypoints and RANSAC."""
    if (
        not isinstance(ransac_reproj_threshold, (int, float))
        or isinstance(ransac_reproj_threshold, bool)
        or not np.isfinite(ransac_reproj_threshold)
        or ransac_reproj_threshold <= 0
    ):
        raise ValueError("RANSAC threshold must be a positive number")

    if not isinstance(keypoints1, (list, tuple)):
        raise ValueError("Keypoints1 must be a list or tuple")

    if not isinstance(keypoints2, (list, tuple)):
        raise ValueError("Keypoints2 must be a list or tuple")

    if not isinstance(matches, (list, tuple)):
        raise ValueError("Matches must be a list or tuple")

    if len(matches) < 4:
        return None, None

    for match in matches:
        if (
            match.queryIdx < 0
            or match.queryIdx >= len(keypoints1)
            or match.trainIdx < 0
            or match.trainIdx >= len(keypoints2)
        ):
            raise ValueError("Match indices are outside keypoint bounds")

    points1 = np.float32(
        [keypoints1[match.queryIdx].pt for match in matches]
    ).reshape(-1, 1, 2)

    points2 = np.float32(
        [keypoints2[match.trainIdx].pt for match in matches]
    ).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(
        points1,
        points2,
        cv2.RANSAC,
        ransac_reproj_threshold,
    )

    return homography, mask
