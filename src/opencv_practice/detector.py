from pathlib import Path

import cv2
import numpy as np

from opencv_practice.detection_utils import (
    Detection,
    postprocess_yolo_output,
)


class YOLODetector:
    """YOLOv8 object detector using OpenCV DNN and ONNX."""

    def __init__(
        self,
        model_path: str | Path,
        input_size: tuple[int, int] = (640, 480),
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> None:
        if (
            not isinstance(input_size, tuple)
            or len(input_size) != 2
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
                for value in input_size
            )
        ):
            raise ValueError("Input size must contain two positive integers")

        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

        path = Path(model_path)

        if not path.is_file():
            raise FileNotFoundError(f"Model not found: {path}")

        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect objects in a BGR image."""
        if not isinstance(image, np.ndarray):
            raise ValueError("Image must be a NumPy array")

        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.shape[0] == 0
            or image.shape[1] == 0
        ):
            raise ValueError("Image must be a non-empty BGR image")

        if image.dtype != np.uint8:
            raise ValueError("Image must have uint8 dtype")

        image_height, image_width = image.shape[:2]

        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1 / 255.0,
            size=self.input_size,
            swapRB=True,
            crop=False,
        )

        self.net.setInput(blob)
        output = self.net.forward()

        return postprocess_yolo_output(
            output,
            image_shape=(image_height, image_width),
            model_input_size=self.input_size,
            confidence_threshold=self.confidence_threshold,
            iou_threshold=self.iou_threshold,
        )


def draw_detections(
    image: np.ndarray,
    detections: list[Detection],
    class_names: dict[int, str] | None = None,
) -> np.ndarray:
    """Draw detection boxes and labels on a copy of the image."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array")

    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] == 0
        or image.shape[1] == 0
    ):
        raise ValueError("Image must be a non-empty BGR image")

    if image.dtype != np.uint8:
        raise ValueError("Image must have uint8 dtype")

    if not isinstance(detections, list):
        raise ValueError("Detections must be a list")

    if any(not isinstance(item, Detection) for item in detections):
        raise ValueError("All items must be Detection instances")

    if class_names is not None and not isinstance(class_names, dict):
        raise ValueError("Class names must be a dictionary or None")

    result = image.copy()

    for detection in detections:
        x1, y1, x2, y2 = detection.box

        class_name = (
            class_names.get(detection.class_id, str(detection.class_id))
            if class_names is not None
            else str(detection.class_id)
        )

        label = f"{class_name}: {detection.confidence:.2f}"

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            result,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    return result
