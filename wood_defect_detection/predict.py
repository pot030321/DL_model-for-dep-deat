#!/usr/bin/env python3
"""Run the trained multiclass wood-defect detector on an image or folder."""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    parser.add_argument("--source", required=True, help="Image, folder, video, or camera index")
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--conf", type=float, default=0.75)
    parser.add_argument("--device", default="0", help="GPU index or 'cpu'")
    parser.add_argument("--project", default=str(ROOT / "runs" / "predict"))
    parser.add_argument("--name", default="wood_defects")
    args = parser.parse_args()

    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
