
"""Synthetic monocular visual odometry experiment.

The scene contains textured 3D planes with different orientations.
Frames are rendered using perspective projection and a depth buffer.
"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from opencv_practice.visual_odometry import estimate_frame_motion


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_PATH = OUTPUT_DIR / "visual_odometry_trajectory.png"

WIDTH = 640
HEIGHT = 480
FRAME_COUNT = 9
LANDMARK_COUNT = 350
PATCH_SIZE = 128
RANDOM_SEED = 42

FOCAL_LENGTH = 520.0
CAMERA_STEP = np.array([0.18, 0.08, 0.0], dtype=np.float64)


def create_texture(rng, index):
    """Create a detailed, repeatable texture with distinctive features."""
    texture = rng.integers(
        0, 256, (PATCH_SIZE, PATCH_SIZE), dtype=np.uint8
    )

    texture = cv2.GaussianBlur(texture, (3, 3), 0.7)

    for _ in range(25):
        center = tuple(
            rng.integers(8, PATCH_SIZE - 8, size=2).tolist()
        )
        radius = int(rng.integers(2, 11))
        color = int(rng.choice([0, 255]))
        cv2.circle(texture, center, radius, color, -1)

    for _ in range(18):
        p1 = tuple(rng.integers(0, PATCH_SIZE, size=2).tolist())
        p2 = tuple(rng.integers(0, PATCH_SIZE, size=2).tolist())
        color = int(rng.choice([0, 255]))
        cv2.line(texture, p1, p2, color, 2)

    cv2.putText(
        texture,
        str(index),
        (8, PATCH_SIZE - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        255,
        2,
        cv2.LINE_AA,
    )

    return texture


def create_scene():
    """Create textured planar landmarks with varied 3D orientations."""
    rng = np.random.default_rng(RANDOM_SEED)

    centers = np.column_stack(
        (
            rng.uniform(-8.0, 8.0, LANDMARK_COUNT),
            rng.uniform(-6.0, 6.0, LANDMARK_COUNT),
            rng.uniform(8.0, 24.0, LANDMARK_COUNT),
        )
    )

    sizes = rng.uniform(0.65, 1.15, LANDMARK_COUNT)

    rotations = []
    textures = []

    for index in range(LANDMARK_COUNT):
        angles = rng.uniform(-0.55, 0.55, size=3)
        rotation_vector = angles.astype(np.float64)

        rotation, _ = cv2.Rodrigues(rotation_vector)
        rotations.append(rotation)
        textures.append(create_texture(rng, index))

    return centers, sizes, rotations, textures


def render_frame(
    centers,
    sizes,
    rotations,
    textures,
    camera_position,
    camera_matrix,
):
    """Render oriented 3D planes with perspective and per-pixel depth."""
    frame = np.full((HEIGHT, WIDTH, 3), 18, dtype=np.uint8)
    depth_buffer = np.full(
        (HEIGHT, WIDTH), np.inf, dtype=np.float32
    )

    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    coordinates = np.linspace(
        -0.5, 0.5, PATCH_SIZE, dtype=np.float64
    )

    local_x, local_y = np.meshgrid(coordinates, coordinates)

    source_corners = np.array(
        [
            [0, 0],
            [PATCH_SIZE - 1, 0],
            [PATCH_SIZE - 1, PATCH_SIZE - 1],
            [0, PATCH_SIZE - 1],
        ],
        dtype=np.float32,
    )

    # Render farther planes first; the depth buffer resolves overlaps.
    order = np.argsort(
        [
            np.linalg.norm(center - camera_position)
            for center in centers
        ]
    )[::-1]

    for index in order:
        center = centers[index]
        size = sizes[index]
        rotation = rotations[index]
        texture = textures[index]

        local_points = np.column_stack(
            (
                local_x.ravel() * size,
                local_y.ravel() * size,
                np.zeros(PATCH_SIZE * PATCH_SIZE),
            )
        )

        world_points = local_points @ rotation.T + center
        camera_points = world_points - camera_position

        corner_local = np.array(
            [
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ],
            dtype=np.float64,
        ) * size

        world_corners = corner_local @ rotation.T + center
        camera_corners = world_corners - camera_position

        if np.any(camera_corners[:, 2] <= 0):
            continue

        projected = np.column_stack(
            (
                fx * camera_corners[:, 0] / camera_corners[:, 2] + cx,
                fy * camera_corners[:, 1] / camera_corners[:, 2] + cy,
            )
        ).astype(np.float32)

        x0 = max(0, int(np.floor(projected[:, 0].min())))
        y0 = max(0, int(np.floor(projected[:, 1].min())))
        x1 = min(WIDTH, int(np.ceil(projected[:, 0].max())) + 1)
        y1 = min(HEIGHT, int(np.ceil(projected[:, 1].max())) + 1)

        if x1 - x0 < 5 or y1 - y0 < 5:
            continue

        destination = projected - np.array(
            [x0, y0], dtype=np.float32
        )

        transform = cv2.getPerspectiveTransform(
            source_corners, destination
        )

        roi_size = (x1 - x0, y1 - y0)

        warped = cv2.warpPerspective(
            texture,
            transform,
            roi_size,
            flags=cv2.INTER_LINEAR,
        )

        mask = cv2.warpPerspective(
            np.full(
                (PATCH_SIZE, PATCH_SIZE), 255, dtype=np.uint8
            ),
            transform,
            roi_size,
            flags=cv2.INTER_NEAREST,
        ) > 0

        source_depth = camera_points[:, 2].reshape(
            PATCH_SIZE, PATCH_SIZE
        ).astype(np.float32)

        warped_depth = cv2.warpPerspective(
            source_depth,
            transform,
            roi_size,
            flags=cv2.INTER_LINEAR,
        )

        depth_roi = depth_buffer[y0:y1, x0:x1]
        frame_roi = frame[y0:y1, x0:x1]

        visible = mask & (warped_depth > 0) & (
            warped_depth < depth_roi
        )

        frame_roi[visible] = warped[visible, None]
        depth_roi[visible] = warped_depth[visible]

    return frame


def rotation_error_degrees(rotation):
    """Calculate rotation angle relative to an identity rotation."""
    cosine = (np.trace(rotation) - 1.0) / 2.0
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    camera_matrix = np.array(
        [
            [FOCAL_LENGTH, 0.0, WIDTH / 2],
            [0.0, FOCAL_LENGTH, HEIGHT / 2],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    centers, sizes, rotations, textures = create_scene()

    true_positions = np.array(
        [index * CAMERA_STEP for index in range(FRAME_COUNT)]
    )

    frames = [
        render_frame(
            centers,
            sizes,
            rotations,
            textures,
            position,
            camera_matrix,
        )
        for position in true_positions
    ]

    estimated_positions = [np.zeros(3, dtype=np.float64)]
    direction_errors = []
    inlier_counts = []
    match_counts = []
    rotation_errors = []

    true_direction = CAMERA_STEP / np.linalg.norm(CAMERA_STEP)

    for index, (frame1, frame2) in enumerate(
        zip(frames, frames[1:])
    ):
        motion = estimate_frame_motion(
            frame1,
            frame2,
            camera_matrix,
            n_features=2500,
            ratio=0.8,
            ransac_threshold=1.0,
        )

        if motion is None:
            raise RuntimeError(
                f"Could not estimate camera motion for frame pair {index}"
            )

        camera_displacement = (
            -motion.rotation.T @ motion.translation.ravel()
        )

        magnitude = np.linalg.norm(camera_displacement)

        if magnitude < 1e-8:
            raise RuntimeError(
                f"Invalid translation estimate for frame pair {index}"
            )

        estimated_direction = camera_displacement / magnitude

        cosine = np.clip(
            np.dot(estimated_direction, true_direction),
            -1.0,
            1.0,
        )

        direction_error = float(
            np.degrees(np.arccos(cosine))
        )

        direction_errors.append(direction_error)
        inlier_counts.append(motion.num_inliers)
        match_counts.append(motion.num_matches)
        rotation_errors.append(
            rotation_error_degrees(motion.rotation)
        )

        estimated_positions.append(
            estimated_positions[-1] + estimated_direction
        )

        print(
            f"Frame {index:02d} -> {index + 1:02d}: "
            f"matches={motion.num_matches}, "
            f"inliers={motion.num_inliers}, "
            f"direction_error={direction_error:.2f} deg"
        )

    estimated_positions = np.asarray(estimated_positions)

    true_distance = np.linalg.norm(
        true_positions[-1] - true_positions[0]
    )

    estimated_distance = np.linalg.norm(
        estimated_positions[-1] - estimated_positions[0]
    )

    if estimated_distance < 1e-8:
        raise RuntimeError("Estimated trajectory has zero length")

    estimated_positions *= true_distance / estimated_distance

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        true_positions[:, 0],
        true_positions[:, 1],
        "o-",
        label="Ground truth",
    )

    axes[0].plot(
        estimated_positions[:, 0],
        estimated_positions[:, 1],
        "s--",
        label="Estimated VO (scale-aligned)",
    )

    axes[0].scatter(
        true_positions[0, 0],
        true_positions[0, 1],
        marker="*",
        s=180,
        label="Start",
    )

    axes[0].set_title("Camera trajectory")
    axes[0].set_xlabel("X position")
    axes[0].set_ylabel("Y position")
    axes[0].axis("equal")
    axes[0].grid(True)
    axes[0].legend()

    frame_pairs = np.arange(1, FRAME_COUNT)

    axes[1].bar(
        frame_pairs,
        inlier_counts,
        label="RANSAC inliers",
    )

    axes[1].set_title("Visual odometry feature inliers")
    axes[1].set_xlabel("Frame pair")
    axes[1].set_ylabel("Number of inliers")
    axes[1].set_xticks(frame_pairs)
    axes[1].grid(axis="y")
    axes[1].legend()

    figure.suptitle("Synthetic Monocular Visual Odometry")
    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi=160)
    plt.close(figure)

    print("\nExperiment summary")
    print(f"3D landmarks: {LANDMARK_COUNT}")
    print(f"Frames: {FRAME_COUNT}")
    print(f"Mean direction error: {np.mean(direction_errors):.2f} deg")
    print(f"Mean rotation error: {np.mean(rotation_errors):.2f} deg")
    print(f"Mean RANSAC inliers: {np.mean(inlier_counts):.1f}")
    print(f"Mean matches: {np.mean(match_counts):.1f}")
    print(f"Visualization: {OUTPUT_PATH}")
    print("Trajectory scale was aligned using ground truth for visualization.")


if __name__ == "__main__":
    main()
