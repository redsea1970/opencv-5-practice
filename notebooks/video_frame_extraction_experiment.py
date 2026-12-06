from pathlib import Path

import cv2
import numpy as np

from opencv_practice.image_utils import resize_image, save_image
from opencv_practice.video_utils import iter_video_frames_by_interval


ROOT = Path(__file__).resolve().parents[1]
INPUT_IMAGE = ROOT / "data" / "sample.png"
VIDEO_PATH = ROOT / "outputs" / "sample_uav_video.avi"
FRAMES_DIR = ROOT / "outputs" / "video_frames"

FPS = 10
DURATION_SECONDS = 5
INTERVAL_SECONDS = 0.5
OUTPUT_WIDTH = 320
OUTPUT_HEIGHT = 240


def main():
    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(f"Could not load image: {INPUT_IMAGE}")

    height, width = image.shape[:2]

    VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(VIDEO_PATH),
        cv2.VideoWriter_fourcc(*"MJPG"),
        FPS,
        (width, height),
    )

    if not writer.isOpened():
        writer.release()
        raise OSError(f"Could not create video: {VIDEO_PATH}")

    try:
        for index in range(FPS * DURATION_SECONDS):
            matrix = np.float32([
                [1, 0, index * 2],
                [0, 1, 0],
            ])

            frame = cv2.warpAffine(
                image,
                matrix,
                (width, height),
            )

            writer.write(frame)
    finally:
        writer.release()

    extracted_count = 0

    for index, (timestamp, frame) in enumerate(
        iter_video_frames_by_interval(
            VIDEO_PATH,
            INTERVAL_SECONDS,
        )
    ):
        resized = resize_image(
            frame,
            OUTPUT_WIDTH,
            OUTPUT_HEIGHT,
        )

        output_path = FRAMES_DIR / f"frame_{index:03d}.jpg"

        if not save_image(str(output_path), resized):
            raise OSError(f"Could not save frame: {output_path}")

        print(
            f"Frame {index}: "
            f"{timestamp:.1f}s, "
            f"size={resized.shape[1]}x{resized.shape[0]}"
        )

        extracted_count += 1

    print(f"\nVideo created: {VIDEO_PATH}")
    print(f"Extracted frames: {extracted_count}")
    print(f"Output directory: {FRAMES_DIR}")


if __name__ == "__main__":
    main()