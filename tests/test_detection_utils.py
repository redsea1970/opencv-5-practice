import numpy as np
import pytest

from opencv_practice.detection_utils import (
    Detection,
    postprocess_yolo_output,
)


@pytest.fixture
def yolo_output():
    """Synthetic YOLOv8 output with overlapping and invalid detections."""
    return np.array(
        [
            [50, 50, 20, 20, 0.90, 0.10],
            [51, 50, 20, 20, 0.80, 0.20],
            [100, 100, 20, 20, 0.10, 0.85],
            [150, 150, 20, 20, 0.05, 0.20],
            [-5, 20, 20, 20, 0.95, 0.05],
            [190, 190, 20, 20, 0.90, 0.10],
            [30, 30, 0, 20, 0.90, 0.10],
            [170, 30, 20, 20, 0.10, 0.70],
        ],
        dtype=np.float32,
    )


def test_detection_dataclass():
    detection = Detection(
        box=(10, 20, 50, 60),
        confidence=0.95,
        class_id=2,
    )

    assert detection.box == (10, 20, 50, 60)
    assert detection.confidence == 0.95
    assert detection.class_id == 2


def test_detection_is_immutable():
    detection = Detection((10, 20, 50, 60), 0.95, 2)

    with pytest.raises(AttributeError):
        detection.class_id = 3


def test_postprocess_yolo_output(yolo_output):
    detections = postprocess_yolo_output(
        yolo_output,
        image_shape=(200, 400),
        model_input_size=(200, 200),
    )

    assert len(detections) == 5
    assert all(isinstance(item, Detection) for item in detections)

    assert detections[0].confidence == pytest.approx(0.95)
    assert detections[0].box == (0, 10, 10, 30)

    assert detections[1].confidence == pytest.approx(0.90)
    assert detections[1].box == (80, 40, 120, 60)

    assert detections[2].box == (360, 180, 400, 200)
    assert detections[3].class_id == 1
    assert detections[3].box == (180, 90, 220, 110)
    assert detections[4].class_id == 1

    confidences = [item.confidence for item in detections]
    assert confidences == sorted(confidences, reverse=True)


def test_postprocess_accepts_feature_first_output(yolo_output):
    detections = postprocess_yolo_output(
        yolo_output.T,
        image_shape=(200, 400),
        model_input_size=(200, 200),
    )

    assert len(detections) == 5


def test_postprocess_accepts_batched_output(yolo_output):
    output = yolo_output.T[np.newaxis, ...]

    detections = postprocess_yolo_output(
        output,
        image_shape=(200, 400),
        model_input_size=(200, 200),
    )

    assert len(detections) == 5


def test_postprocess_filters_low_confidence(yolo_output):
    detections = postprocess_yolo_output(
        yolo_output,
        image_shape=(200, 200),
        confidence_threshold=0.99,
    )

    assert detections == []


def test_postprocess_keeps_different_classes(yolo_output):
    detections = postprocess_yolo_output(
        yolo_output,
        image_shape=(200, 400),
        model_input_size=(200, 200),
    )

    class_ids = {item.class_id for item in detections}

    assert class_ids == {0, 1}


def test_postprocess_custom_thresholds(yolo_output):
    detections = postprocess_yolo_output(
        yolo_output,
        image_shape=(200, 400),
        model_input_size=(200, 200),
        confidence_threshold=0.75,
        iou_threshold=0.3,
    )

    assert len(detections) == 4


def test_postprocess_clips_boxes_to_image():
    output = np.array(
        [
            [5, 5, 20, 20, 0.9, 0.1],
            [195, 195, 20, 20, 0.9, 0.1],
        ],
        dtype=np.float32,
    )

    detections = postprocess_yolo_output(
        output,
        image_shape=(200, 200),
        model_input_size=(200, 200),
    )

    assert detections[0].box == (0, 0, 15, 15)
    assert detections[1].box == (185, 185, 200, 200)


def test_postprocess_empty_candidates():
    output = np.zeros((8, 6), dtype=np.float32)

    detections = postprocess_yolo_output(
        output,
        image_shape=(200, 200),
    )

    assert detections == []


def test_postprocess_invalid_output_type():
    with pytest.raises(ValueError, match="NumPy array"):
        postprocess_yolo_output(
            [[1, 2, 3]],
            image_shape=(200, 200),
        )


@pytest.mark.parametrize(
    "output",
    [
        np.array([["invalid"] * 6] * 8),
        np.zeros((8, 6), dtype=bool),
    ],
)
def test_postprocess_invalid_output_dtype(output):
    with pytest.raises(ValueError, match="numeric"):
        postprocess_yolo_output(output, image_shape=(200, 200))


@pytest.mark.parametrize(
    "output",
    [
        np.zeros(10, dtype=np.float32),
        np.zeros((1, 2, 3, 4), dtype=np.float32),
    ],
)
def test_postprocess_invalid_output_dimensions(output):
    with pytest.raises(ValueError, match="2D or single-batch 3D"):
        postprocess_yolo_output(output, image_shape=(200, 200))


def test_postprocess_invalid_batch_size():
    output = np.zeros((2, 8, 6), dtype=np.float32)

    with pytest.raises(ValueError, match="exactly one batch"):
        postprocess_yolo_output(output, image_shape=(200, 200))


def test_postprocess_insufficient_features():
    output = np.zeros((8, 5), dtype=np.float32)

    with pytest.raises(ValueError, match="coordinates and class scores"):
        postprocess_yolo_output(output, image_shape=(200, 200))


def test_postprocess_non_finite_output():
    output = np.zeros((8, 6), dtype=np.float32)
    output[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        postprocess_yolo_output(output, image_shape=(200, 200))


@pytest.mark.parametrize(
    "image_shape",
    [
        [200, 200],
        (200,),
        (0, 200),
        (-1, 200),
        (200, 200.5),
        (200, True),
    ],
)
def test_postprocess_invalid_image_shape(yolo_output, image_shape):
    with pytest.raises(ValueError, match="Image shape"):
        postprocess_yolo_output(yolo_output, image_shape=image_shape)


@pytest.mark.parametrize(
    "model_input_size",
    [
        [640, 640],
        (640,),
        (0, 640),
        (640, -1),
        (640.5, 640),
        (640, True),
    ],
)
def test_postprocess_invalid_model_input_size(
    yolo_output,
    model_input_size,
):
    with pytest.raises(ValueError, match="Model input size"):
        postprocess_yolo_output(
            yolo_output,
            image_shape=(200, 200),
            model_input_size=model_input_size,
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"],
)
def test_postprocess_invalid_confidence_threshold(
    yolo_output,
    threshold,
):
    with pytest.raises(ValueError, match="Confidence threshold"):
        postprocess_yolo_output(
            yolo_output,
            image_shape=(200, 200),
            confidence_threshold=threshold,
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"],
)
def test_postprocess_invalid_iou_threshold(
    yolo_output,
    threshold,
):
    with pytest.raises(ValueError, match="IoU threshold"):
        postprocess_yolo_output(
            yolo_output,
            image_shape=(200, 200),
            iou_threshold=threshold,
        )


def test_postprocess_skips_zero_area_boxes(monkeypatch):
    output = np.array(
        [[50, 50, 0, 20, 0.9, 0.1]],
        dtype=np.float32,
    )

    monkeypatch.setattr(
        "opencv_practice.detection_utils.cv2.dnn.NMSBoxes",
        lambda *args: np.array([0]),
    )

    detections = postprocess_yolo_output(
        output,
        image_shape=(200, 200),
        model_input_size=(200, 200),
    )

    assert detections == []



def test_postprocess_skips_class_without_nms_indices(monkeypatch):
    output = np.array(
        [[50, 50, 20, 20, 0.9, 0.1]],
        dtype=np.float32,
    )

    monkeypatch.setattr(
        "opencv_practice.detection_utils.cv2.dnn.NMSBoxes",
        lambda *args: (),
    )

    detections = postprocess_yolo_output(
        output,
        image_shape=(200, 200),
        model_input_size=(200, 200),
    )

    assert detections == []
