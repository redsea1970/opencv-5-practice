from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def _open_video(video_path: str | Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        capture.release()
        raise FileNotFoundError(f"Could not open video: {video_path}")

    return capture


def get_video_info(video_path: str | Path) -> dict:
    capture = _open_video(video_path)

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        duration = frame_count / fps if fps > 0 else 0.0

        return {
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration": duration,
        }
    finally:
        capture.release()

def extract_frame(
    video_path: str | Path,
    timestamp_seconds: float,
) -> np.ndarray:
    """Extract a single video frame at the specified timestamp."""
    if not np.isfinite(timestamp_seconds) or timestamp_seconds < 0:
        raise ValueError("Timestamp must be a non-negative finite number")

    capture = _open_video(video_path)

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0.0

        if timestamp_seconds >= duration:
            raise ValueError(
                f"Timestamp {timestamp_seconds} is outside video duration"
            )

        capture.set(
            cv2.CAP_PROP_POS_MSEC,
            timestamp_seconds * 1000,
        )

        success, frame = capture.read()

        if not success:
            raise ValueError(
                f"Could not read frame at {timestamp_seconds} seconds"
            )

        return frame
    finally:
        capture.release()

def iter_video_frames_by_interval(
    video_path: str | Path,
    interval_seconds: float,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield video frames at regular time intervals with timestamps."""
    if not np.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("Interval must be a positive finite number")

    capture = _open_video(video_path)

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            raise ValueError("Video FPS must be greater than zero")

        frame_interval = max(1, round(interval_seconds * fps))
        frame_index = 0

        while True:
            success, frame = capture.read()

            if not success:
                break

            if frame_index % frame_interval == 0:
                timestamp = frame_index / fps
                yield timestamp, frame

            frame_index += 1
    finally:
        capture.release()


def read_video_frames(video_path: str | Path) -> list[np.ndarray]:
    capture = _open_video(video_path)
    frames = []

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            frames.append(frame)

        return frames
    finally:
        capture.release()

def iter_video_frames(video_path: str | Path) -> Iterator[np.ndarray]:
    """Yield video frames one at a time."""
    capture = _open_video(video_path)

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            yield frame
    finally:
        capture.release()


def write_video(
    output_path: str | Path,
    frames: list[np.ndarray],
    fps: float = 30.0,
) -> None:
    if not frames:
        raise ValueError("Frames list cannot be empty")

    if fps <= 0:
        raise ValueError("FPS must be greater than zero")

    first_frame = frames[0]

    if first_frame.ndim != 3 or first_frame.shape[2] != 3:
        raise ValueError("Frames must be color images with 3 channels")

    height, width = first_frame.shape[:2]

    if height == 0 or width == 0:
        raise ValueError("Frame dimensions must be greater than zero")

    for frame in frames:
        if (
            frame.shape != first_frame.shape
            or frame.dtype != np.uint8
        ):
            raise ValueError("All frames must have the same shape and uint8 dtype")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        writer.release()
        raise OSError(f"Could not create video: {output_path}")

    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
