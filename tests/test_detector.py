from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from opencv_practice.detection_utils import Detection
from opencv_practice.detector import YOLODetector, draw_detections


@pytest.fixture
def fake_net(monkeypatch):
    net = MagicMock()
    net.forward.return_value = np.zeros((1, 84, 10), dtype=np.float32)
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", MagicMock(return_value=net))
    return net


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "model.onnx"
    path.touch()
    return path


def test_detector_initializes_with_default_settings(fake_net, model_file):
    detector = YOLODetector(model_file)

    assert detector.input_size == (640, 480)
    assert detector.confidence_threshold == 0.25
    assert detector.iou_threshold == 0.45
    cv2.dnn.readNetFromONNX.assert_called_once_with(str(model_file))
    fake_net.setPreferableBackend.assert_called_once_with(cv2.dnn.DNN_BACKEND_OPENCV)
    fake_net.setPreferableTarget.assert_called_once_with(cv2.dnn.DNN_TARGET_CPU)


def test_detector_initializes_with_custom_settings(fake_net, model_file):
    detector = YOLODetector(
        model_file,
        input_size=(320, 320),
        confidence_threshold=0.4,
        iou_threshold=0.3,
    )

    assert detector.input_size == (320, 320)
    assert detector.confidence_threshold == 0.4
    assert detector.iou_threshold == 0.3


@pytest.mark.parametrize(
    "input_size",
    [
        (640,),
        (640, 480, 320),
        [640, 480],
        (0, 480),
        (640, 0),
        (-1, 480),
        (640, -1),
        (640.0, 480),
        (True, 480),
    ],
)
def test_detector_rejects_invalid_input_size(fake_net, model_file, input_size):
    with pytest.raises(ValueError, match="Input size"):
        YOLODetector(model_file, input_size=input_size)


def test_detector_rejects_missing_model(fake_net, tmp_path):
    with pytest.raises(FileNotFoundError, match="Model not found"):
        YOLODetector(tmp_path / "missing.onnx")


def test_detector_detects_objects(fake_net, model_file, monkeypatch):
    detector = YOLODetector(model_file)
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    expected = [Detection(box=(10, 20, 100, 120), confidence=0.9, class_id=0)]
    monkeypatch.setattr(
        "opencv_practice.detector.postprocess_yolo_output",
        MagicMock(return_value=expected),
    )

    result = detector.detect(image)

    assert result == expected
    fake_net.setInput.assert_called_once()
    fake_net.forward.assert_called_once()


@pytest.mark.parametrize(
    "image",
    [
        "not an image",
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 1), dtype=np.uint8),
        np.zeros((0, 10, 3), dtype=np.uint8),
        np.zeros((10, 0, 3), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
)
def test_detector_rejects_invalid_images(fake_net, model_file, image):
    detector = YOLODetector(model_file)

    with pytest.raises(ValueError):
        detector.detect(image)


def test_draw_detections_returns_copy_and_draws_box():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    original = image.copy()
    detections = [Detection(box=(10, 20, 80, 90), confidence=0.95, class_id=0)]

    result = draw_detections(image, detections, {0: "person"})

    assert result is not image
    assert np.array_equal(image, original)
    assert np.any(result != image)


def test_draw_detections_without_class_names():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = [Detection(box=(10, 10, 50, 50), confidence=0.8, class_id=2)]

    result = draw_detections(image, detections)

    assert np.any(result != image)


@pytest.mark.parametrize(
    "image",
    [
        "not an image",
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 1), dtype=np.uint8),
        np.zeros((0, 10, 3), dtype=np.uint8),
        np.zeros((10, 0, 3), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
)
def test_draw_detections_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        draw_detections(image, [])


def test_draw_detections_rejects_non_list_detections():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="Detections must be a list"):
        draw_detections(image, ())


def test_draw_detections_rejects_invalid_detection_items():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="Detection instances"):
        draw_detections(image, ["invalid"])


def test_draw_detections_rejects_invalid_class_names():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="Class names"):
        draw_detections(image, [], ["person"])
