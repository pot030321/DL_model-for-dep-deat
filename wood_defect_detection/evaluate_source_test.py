#!/usr/bin/env python3
"""Evaluate the model on the held-out source-domain test split."""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    parser.add_argument("--data", default=str(ROOT / "data" / "data.yaml"))
    parser.add_argument("--manifest", default=str(ROOT / "data" / "manifest.json"))
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=4,
        device=args.device,
        plots=True,
    )
    box = metrics.box
    manifest = json.loads(Path(args.manifest).read_text())
    test_counts = manifest["counts"]["test"]
    class_metrics = {}
    for row_index, class_id in enumerate(box.ap_class_index):
        class_id = int(class_id)
        class_metrics[metrics.names[class_id]] = {
            "precision": float(box.p[row_index]),
            "recall": float(box.r[row_index]),
            "mAP50": float(box.ap50[row_index]),
            "mAP50_95": float(box.ap[row_index].mean()),
        }
    result = {
        "images": test_counts["unique_images"],
        "ground_truth_boxes": test_counts["boxes_after_sampling"],
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "classes": class_metrics,
    }
    out = ROOT / "metrics" / "source_test_run.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
