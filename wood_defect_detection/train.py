#!/usr/bin/env python3
"""Train the 13-class YOLO11s wood-surface detector."""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data" / "data.yaml"))
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(ROOT / "runs"),
        name="wood_defect_yolo11s_multiclass_adamw",
        exist_ok=True,
        patience=10,
        seed=42,
        deterministic=True,
        cache=False,
        plots=True,
        save=True,
        close_mosaic=5,
        hsv_h=0.005,
        hsv_s=0.15,
        hsv_v=0.20,
        cls=0.8,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
    )


if __name__ == "__main__":
    main()
