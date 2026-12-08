#!/usr/bin/env python3
"""Measure detections on clean MVTec Wood images at several confidence levels."""
import argparse
import json
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    parser.add_argument("--image-dir", default=str(ROOT / "normal_images"))
    parser.add_argument("--expected-images", type=int, default=266)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    images = sorted([*image_dir.glob("*.png"), *image_dir.glob("*.jpg"), *image_dir.glob("*.jpeg")])
    if len(images) != args.expected_images:
        raise SystemExit(f"Expected {args.expected_images} clean images, found {len(images)}")
    model = YOLO(args.weights)
    predictions = model.predict(
        source=[str(path) for path in images],
        imgsz=args.imgsz,
        batch=args.batch,
        conf=0.05,
        device=args.device,
        verbose=False,
        save=False,
    )

    result = {"images": len(images), "thresholds": {}}
    for threshold in (0.25, 0.50, 0.65, 0.75, 0.85, 0.90):
        class_counts = Counter()
        class_image_counts = Counter()
        images_with_detections = 0
        total_boxes = 0
        for prediction in predictions:
            if prediction.boxes is None or len(prediction.boxes) == 0:
                continue
            keep = prediction.boxes.conf >= threshold
            classes = prediction.boxes.cls[keep].cpu().tolist()
            if classes:
                images_with_detections += 1
                total_boxes += len(classes)
                class_counts.update(model.names[int(cls)] for cls in classes)
                class_image_counts.update({model.names[int(cls)] for cls in classes})
        result["thresholds"][str(threshold)] = {
            "images_with_any_detection": images_with_detections,
            "false_positive_image_rate": images_with_detections / len(images),
            "detections_on_clean_images": total_boxes,
            "detections_per_image": total_boxes / len(images),
            "detections_by_class": dict(class_counts),
            "images_with_detection_by_class": dict(class_image_counts),
        }
    out = ROOT / "metrics" / "normal_clean_images_run.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
