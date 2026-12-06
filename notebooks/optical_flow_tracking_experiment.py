from pathlib import Path

import cv2
import numpy as np

from opencv_practice.tracking_utils import (
    detect_tracking_points,
    track_points_lk,
)


ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = ROOT / "data" / "sample.png"
OUTPUT_DIR = ROOT / "outputs"

FRAME_COUNT = 20
SHIFT_X = 3
SHIFT_Y = 2


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    source = cv2.imread(str(IMAGE_PATH))
    if source is None:
        raise FileNotFoundError(f"Cannot load image: {IMAGE_PATH}")

    height, width = source.shape[:2]

    frames = []
    for index in range(FRAME_COUNT):
        matrix = np.float32(
            [
                [1, 0, index * SHIFT_X],
                [0, 1, index * SHIFT_Y],
            ]
        )
        frame = cv2.warpAffine(source, matrix, (width, height))
        frames.append(frame)

    points = detect_tracking_points(frames[0])
    if points is None:
        raise RuntimeError("No tracking points detected")

    trail = np.zeros_like(frames[0])
    tracked_count = len(points)

    for previous_frame, next_frame in zip(frames, frames[1:]):
        next_points, status, _ = track_points_lk(
            previous_frame,
            next_frame,
            points,
        )

        if next_points is None or status is None:
            break

        good_new = next_points[status.ravel() == 1]
        good_old = points[status.ravel() == 1]

        for old, new in zip(good_old, good_new):
            x_old, y_old = old.ravel()
            x_new, y_new = new.ravel()

            cv2.line(
                trail,
                (int(x_old), int(y_old)),
                (int(x_new), int(y_new)),
                (0, 255, 0),
                2,
            )

        points = good_new.reshape(-1, 1, 2).astype(np.float32)
        tracked_count = len(points)

        if tracked_count == 0:
            break

    result = frames[-1].copy()
    result = cv2.add(result, trail)

    if len(points) > 0:
        for point in points:
            x, y = point.ravel()
            cv2.circle(
                result,
                (int(x), int(y)),
                4,
                (0, 0, 255),
                -1,
            )

    image_output = OUTPUT_DIR / "optical_flow_tracking.png"
    video_output = OUTPUT_DIR / "optical_flow_tracking.mp4"

    cv2.imwrite(str(image_output), result)

    writer = cv2.VideoWriter(
        str(video_output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output video")

    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    print(f"Initial tracking points: {len(detect_tracking_points(frames[0]))}")
    print(f"Points tracked at final frame: {tracked_count}")
    print(f"Visualization: {image_output}")
    print(f"Synthetic video: {video_output}")


if __name__ == "__main__":
    main()