import cv2
import numpy as np
import pytest


from opencv_practice.video_utils import (
    extract_frame,
    get_video_info,
    iter_video_frames,
    iter_video_frames_by_interval,
    read_video_frames,
)


@pytest.fixture
def sample_video(tmp_path):
    path = tmp_path / "sample.avi"
    width, height, fps = 64, 48, 10
    frame_count = 5

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        pytest.skip("MJPG video codec is not available")

    for index in range(frame_count):
        frame = np.full(
            (height, width, 3),
            index * 40,
            dtype=np.uint8,
        )
        writer.write(frame)

    writer.release()
    return path


def test_get_video_info(sample_video):
    info = get_video_info(sample_video)

    assert info["fps"] == pytest.approx(10.0)
    assert info["frame_count"] == 5
    assert info["width"] == 64
    assert info["height"] == 48
    assert info["duration"] == pytest.approx(0.5)


def test_read_video_frames(sample_video):
    frames = read_video_frames(sample_video)

    assert len(frames) == 5
    assert frames[0].shape == (48, 64, 3)
    assert frames[0].dtype == np.uint8


def test_get_video_info_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Could not open video"):
        get_video_info(tmp_path / "missing.avi")


def test_read_video_frames_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Could not open video"):
        read_video_frames(tmp_path / "missing.avi")


def test_write_video_and_read_back(tmp_path):
    from opencv_practice.video_utils import write_video

    output = tmp_path / "nested" / "result.avi"
    frames = [
        np.full((48, 64, 3), index * 40, dtype=np.uint8)
        for index in range(5)
    ]

    write_video(output, frames, fps=10)

    assert output.exists()
    assert output.stat().st_size > 0

    saved_frames = read_video_frames(output)
    assert len(saved_frames) == 5
    assert saved_frames[0].shape == (48, 64, 3)


def test_write_video_empty_frames(tmp_path):
    from opencv_practice.video_utils import write_video

    with pytest.raises(ValueError, match="cannot be empty"):
        write_video(tmp_path / "empty.avi", [])


def test_write_video_invalid_fps(tmp_path):
    from opencv_practice.video_utils import write_video

    with pytest.raises(ValueError, match="FPS"):
        write_video(tmp_path / "invalid.avi", [np.zeros((10, 10, 3), dtype=np.uint8)], 0)


def test_write_video_invalid_channels(tmp_path):
    from opencv_practice.video_utils import write_video

    frame = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="3 channels"):
        write_video(tmp_path / "invalid.avi", [frame])


def test_write_video_zero_dimensions(tmp_path):
    from opencv_practice.video_utils import write_video

    frame = np.zeros((0, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="dimensions"):
        write_video(tmp_path / "invalid.avi", [frame])


def test_write_video_different_frame_shapes(tmp_path):
    from opencv_practice.video_utils import write_video

    frames = [
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.zeros((12, 10, 3), dtype=np.uint8),
    ]

    with pytest.raises(ValueError, match="same shape"):
        write_video(tmp_path / "invalid.avi", frames)


def test_write_video_invalid_dtype(tmp_path):
    from opencv_practice.video_utils import write_video

    frame = np.zeros((10, 10, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="uint8"):
        write_video(tmp_path / "invalid.avi", [frame])


def test_write_video_writer_failure(tmp_path, monkeypatch):
    from opencv_practice import video_utils

    class FakeWriter:
        released = False

        def isOpened(self):
            return False

        def release(self):
            self.released = True

    fake_writer = FakeWriter()
    monkeypatch.setattr(
        video_utils.cv2,
        "VideoWriter",
        lambda *args, **kwargs: fake_writer,
    )

    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(OSError, match="Could not create video"):
        video_utils.write_video(tmp_path / "failed.avi", [frame])

    assert fake_writer.released
def test_iter_video_frames(sample_video):
    frames = list(iter_video_frames(sample_video))

    assert len(frames) == 5
    assert frames[0].shape == (48, 64, 3)
    assert frames[0].dtype == np.uint8


def test_iter_video_frames_releases_capture_on_close(
    sample_video,
    monkeypatch,
):
    from opencv_practice import video_utils

    capture = video_utils._open_video(sample_video)

    class FakeCapture:
        released = False

        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    fake_capture = FakeCapture()
    monkeypatch.setattr(
        video_utils,
        "_open_video",
        lambda path: fake_capture,
    )

    frames = iter_video_frames(sample_video)
    next(frames)
    frames.close()

    assert fake_capture.released
    capture.release()

def test_extract_frame(sample_video):
    frame = extract_frame(sample_video, 0.2)

    assert frame.shape == (48, 64, 3)
    assert frame.dtype == np.uint8
    assert np.mean(frame) == pytest.approx(80, abs=5)


@pytest.mark.parametrize("timestamp", [-1, float("nan"), float("inf")])
def test_extract_frame_invalid_timestamp(sample_video, timestamp):
    with pytest.raises(ValueError, match="Timestamp"):
        extract_frame(sample_video, timestamp)


def test_extract_frame_timestamp_outside_duration(sample_video):
    with pytest.raises(ValueError, match="outside video duration"):
        extract_frame(sample_video, 0.5)

def test_extract_frame_read_failure_releases_capture(monkeypatch):
    from opencv_practice import video_utils

    class FakeCapture:
        released = False

        def get(self, property_id):
            if property_id == cv2.CAP_PROP_FPS:
                return 10.0
            if property_id == cv2.CAP_PROP_FRAME_COUNT:
                return 5
            return 0

        def set(self, property_id, value):
            return True

        def read(self):
            return False, None

        def release(self):
            self.released = True

    fake_capture = FakeCapture()

    monkeypatch.setattr(
        video_utils,
        "_open_video",
        lambda path: fake_capture,
    )

    with pytest.raises(ValueError, match="Could not read frame"):
        video_utils.extract_frame("unused.avi", 0.2)

    assert fake_capture.released

def test_iter_video_frames_by_interval(sample_video):
    results = list(iter_video_frames_by_interval(sample_video, 0.2))

    timestamps = [timestamp for timestamp, frame in results]

    assert timestamps == pytest.approx([0.0, 0.2, 0.4])
    assert len(results) == 3
    assert all(frame.shape == (48, 64, 3) for _, frame in results)


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf")])
def test_iter_video_frames_by_interval_invalid_interval(
    sample_video,
    interval,
):
    with pytest.raises(ValueError, match="Interval"):
        list(iter_video_frames_by_interval(sample_video, interval))


def test_iter_video_frames_by_interval_invalid_fps(monkeypatch):
    from opencv_practice import video_utils

    class FakeCapture:
        released = False

        def get(self, property_id):
            return 0.0

        def release(self):
            self.released = True

    fake_capture = FakeCapture()

    monkeypatch.setattr(
        video_utils,
        "_open_video",
        lambda path: fake_capture,
    )

    with pytest.raises(ValueError, match="FPS"):
        list(iter_video_frames_by_interval("unused.avi", 1.0))

    assert fake_capture.released


def test_iter_video_frames_by_interval_releases_on_close(monkeypatch):
    from opencv_practice import video_utils

    class FakeCapture:
        released = False

        def get(self, property_id):
            return 10.0

        def read(self):
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    fake_capture = FakeCapture()

    monkeypatch.setattr(
        video_utils,
        "_open_video",
        lambda path: fake_capture,
    )

    frames = iter_video_frames_by_interval("unused.avi", 0.2)
    next(frames)
    frames.close()

    assert fake_capture.released
