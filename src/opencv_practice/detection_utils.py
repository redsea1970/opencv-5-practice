from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """A detected object with its bounding box, confidence and class ID."""

    box: tuple[int, int, int, int]
    confidence: float
    class_id: int


def postprocess_yolo_output(
    output: np.ndarray,
    image_shape: tuple[int, int],
    model_input_size: tuple[int, int] = (640, 640),
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> list[Detection]:
    """Convert YOLOv8 ONNX output into detections.

    Args:
        output: YOLOv8 output with shape (1, features, candidates),
            (features, candidates) or (candidates, features).
            Each candidate contains [cx, cy, width, height, class scores].
        image_shape: Original image dimensions as (height, width).
        model_input_size: Model input dimensions as (width, height).
        confidence_threshold: Minimum class confidence.
        iou_threshold: NMS intersection-over-union threshold.

    Returns:
        Detections with boxes in original image coordinates.
    """
    if not isinstance(output, np.ndarray):
        raise ValueError("Output must be a NumPy array")

    if output.dtype.kind not in "iuf":
        raise ValueError("Output must contain numeric values")

    if output.ndim == 3:
        if output.shape[0] != 1:
            raise ValueError("Output must contain exactly one batch")
        output = output[0]

    if output.ndim != 2:
        raise ValueError("Output must be a 2D or single-batch 3D array")

    if output.shape[0] >= 6 and output.shape[0] < output.shape[1]:
        output = output.T

    if output.shape[1] < 6:
        raise ValueError("Output must contain box coordinates and class scores")

    if not np.isfinite(output).all():
        raise ValueError("Output must contain finite values")

    if (
        not isinstance(image_shape, tuple)
        or len(image_shape) != 2
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in image_shape
        )
    ):
        raise ValueError("Image shape must contain two positive integers")

    if (
        not isinstance(model_input_size, tuple)
        or len(model_input_size) != 2
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in model_input_size
        )
    ):
        raise ValueError("Model input size must contain two positive integers")

    if (
        not isinstance(confidence_threshold, (int, float))
        or isinstance(confidence_threshold, bool)
        or not np.isfinite(confidence_threshold)
        or not 0 <= confidence_threshold <= 1
    ):
        raise ValueError("Confidence threshold must be between 0 and 1")

    if (
        not isinstance(iou_threshold, (int, float))
        or isinstance(iou_threshold, bool)
        or not np.isfinite(iou_threshold)
        or not 0 <= iou_threshold <= 1
    ):
        raise ValueError("IoU threshold must be between 0 and 1")

    image_height, image_width = image_shape
    input_width, input_height = model_input_size

    scale_x = image_width / input_width
    scale_y = image_height / input_height

    candidates: dict[int, list[tuple[list[float], float]]] = {}

    for row in output:
        class_scores = row[4:]
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])

        if confidence < confidence_threshold:
            continue

        center_x, center_y, box_width, box_height = row[:4]

        x = float(center_x - box_width / 2)
        y = float(center_y - box_height / 2)

        box = [
            x,
            y,
            float(box_width),
            float(box_height),
        ]

        candidates.setdefault(class_id, []).append((box, confidence))

    detections = []

    for class_id, class_candidates in candidates.items():
        boxes = [item[0] for item in class_candidates]
        scores = [item[1] for item in class_candidates]

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            confidence_threshold,
            iou_threshold,
        )

        if len(indices) == 0:
            continue

        for index in np.asarray(indices).reshape(-1):
            x, y, width, height = boxes[int(index)]

            x1 = max(0, min(image_width, int(round(x * scale_x))))
            y1 = max(0, min(image_height, int(round(y * scale_y))))
            x2 = max(0, min(image_width, int(round((x + width) * scale_x))))
            y2 = max(0, min(image_height, int(round((y + height) * scale_y))))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                Detection(
                    box=(x1, y1, x2, y2),
                    confidence=scores[int(index)],
                    class_id=class_id,
                )
            )

    return sorted(
        detections,
        key=lambda detection: detection.confidence,
        reverse=True,
    )