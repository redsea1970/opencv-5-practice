import argparse
from pathlib import Path

import cv2

from opencv_practice.detector import YOLODetector, draw_detections


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLOv8 object detection with OpenCV DNN"
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=str(ROOT / "data" / "sample.png"),
        help="Path to input image",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Confidence threshold",
    )
    args = parser.parse_args()

    image_path = Path(args.image).expanduser()
    if not image_path.is_absolute():
        image_path = Path.cwd() / image_path

    model_path = ROOT / "models" / "yolov8n.onnx"
    classes_path = ROOT / "data" / "coco_classes.txt"

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot load image: {image_path}")

    class_names = {
        index: name
        for index, name in enumerate(
            classes_path.read_text(encoding="utf-8").splitlines()
        )
    }

    if len(class_names) != 80:
        raise RuntimeError("Expected exactly 80 COCO class names")

    detector = YOLODetector(
        model_path,
        confidence_threshold=args.confidence,
    )
    detections = detector.detect(image)
    result = draw_detections(image, detections, class_names)

    output_path = ROOT / "outputs" / f"{image_path.stem}_yolo.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), result):
        raise RuntimeError(f"Cannot save result: {output_path}")

    print(f"Input: {image_path}")
    print(f"Image shape: {image.shape}")
    print(f"Confidence threshold: {args.confidence}")
    print(f"Detections: {len(detections)}")

    for detection in detections:
        name = class_names.get(detection.class_id, str(detection.class_id))
        print(
            f"class={name}, "
            f"confidence={detection.confidence:.3f}, "
            f"box={detection.box}"
        )

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
