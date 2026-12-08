#!/usr/bin/env python3
"""Prepare an image-level split and aligned multi-class wood-defect labels."""
import argparse
import hashlib
import json
import os
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "source_data"
SOURCE_YOLO = ROOT / "source_yolo"
OUT = ROOT / "data"

CLASS_NAMES = [
    "live_knot", "dead_knot", "knot_with_crack", "crack", "resin",
    "marrow", "quartzity", "knot_missing", "blue_stain", "overgrown",
    "hole", "blister", "scratch",
]
WOOD_LABEL_TO_ID = {
    "live_knot": 0,
    "dead_knot": 1,
    "knot_with_crack": 2,
    "crack": 3,
    "resin": 4,
    "marrow": 5,
    "quartzity": 6,
    "knot_missing": 7,
    "blue_stain": 8,
    "overgrown": 9,
}
WATER_CLASS_TO_ID = {"hole": 10, "blister": 11, "crack": 3, "scratch": 12}


def bucket(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) % 100


def split_for(key: str, train_pct: int, val_pct: int) -> str:
    value = bucket(key)
    if value < train_pct:
        return "train"
    if value < train_pct + val_pct:
        return "val"
    return "test"


def add_hardlink(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except FileExistsError:
        pass
    except OSError:
        shutil.copy2(source, target)


def prepared_source_image(name: str) -> Path:
    for old_split in ("train", "val"):
        candidate = SOURCE_YOLO / "images" / old_split / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Prepared source image is missing: {name}")


def main() -> None:
    global DATA_ROOT, SOURCE_YOLO, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "source_data", help="Contains OriginalDataset.zip and the HF cache")
    parser.add_argument("--source-yolo", type=Path, default=ROOT / "source_yolo", help="Images produced by prepare_source_images.py")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    DATA_ROOT = args.data_root.resolve()
    SOURCE_YOLO = args.source_yolo.resolve()
    OUT = args.output.resolve()
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {OUT}")
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    records = {name: [] for name in ("train", "val", "test")}
    ignored_labels = Counter()

    ds = load_dataset(
        "iluvvatar/wood_surface_defects",
        split="train",
        cache_dir=str(DATA_ROOT / "hf_cache"),
        download_mode="reuse_dataset_if_exists",
    ).select_columns(["id", "objects"])

    for row in ds:
        image_id = str(row["id"])
        split = split_for("wood:" + image_id, 80, 10)
        label_lines = []
        class_ids = []
        for obj in row["objects"]:
            raw_label = str(obj["label"]).strip().lower()
            if raw_label not in WOOD_LABEL_TO_ID:
                ignored_labels[raw_label] += 1
                continue
            bb = obj.get("bb", [])
            if len(bb) != 4:
                continue
            cx, cy, bw, bh = map(float, bb)
            cls = WOOD_LABEL_TO_ID[raw_label]
            label_lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            class_ids.append(cls)
        records[split].append({
            "image_name": f"wood_{image_id}.jpg",
            "source_image": prepared_source_image(f"wood_{image_id}.jpg"),
            "labels": label_lines,
            "class_ids": class_ids,
            "source": "large_scale_wood",
        })

    water_zip = DATA_ROOT / "OriginalDataset.zip"
    if not water_zip.is_file():
        raise SystemExit(f"Missing source archive: {water_zip}")
    with zipfile.ZipFile(water_zip) as z:
        water_classes = [
            line.strip().lower()
            for line in z.read("OriginalDataset/classes.txt").decode("utf-8").splitlines()
            if line.strip()
        ]
        if water_classes != ["hole", "blister", "crack", "scratch"]:
            raise SystemExit(f"Unexpected Water-Based class order: {water_classes}")
        image_members = sorted(
            name for name in z.namelist()
            if name.startswith("OriginalDataset/Images/") and name.lower().endswith(".jpg")
        )
        for member in image_members:
            stem = Path(member).stem
            split = split_for("water:" + stem, 70, 15)
            label_member = f"OriginalDataset/Labels/{stem}.txt"
            raw = z.read(label_member).decode("utf-8", "replace") if label_member in z.namelist() else ""
            label_lines = []
            class_ids = []
            for line in raw.splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                source_id = int(parts[0])
                if source_id < 0 or source_id >= len(water_classes):
                    raise SystemExit(f"Invalid water class id {source_id} in {label_member}")
                source_name = water_classes[source_id]
                cls = WATER_CLASS_TO_ID[source_name]
                cx, cy, bw, bh = map(float, parts[1:])
                label_lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                class_ids.append(cls)
            records[split].append({
                "image_name": f"water_{stem}.jpg",
                "source_image": prepared_source_image(f"water_{stem}.jpg"),
                "labels": label_lines,
                "class_ids": class_ids,
                "source": "water_based_coating",
            })

    # Keep the rare wood classes present in both validation and test. The hash
    # split remains the default; only images needed to meet per-class minima move
    # from train, and source images stay grouped by their original identity.
    for source, rates in (
        ("large_scale_wood", {"val": 0.10, "test": 0.10}),
        ("water_based_coating", {"val": 0.15, "test": 0.15}),
    ):
        source_items = [item for split in records for item in records[split] if item["source"] == source]
        totals = Counter(cls for item in source_items for cls in item["class_ids"])
        for cls, total in totals.items():
            for target_split, rate in rates.items():
                target_boxes = max(1, round(total * rate))
                current = sum(
                    item["class_ids"].count(cls)
                    for item in records[target_split]
                    if item["source"] == source
                )
                candidates = [
                    item for item in records["train"]
                    if item["source"] == source and cls in item["class_ids"]
                ]
                candidates.sort(key=lambda item: bucket("stratify:" + item["image_name"]))
                while current < target_boxes and candidates:
                    item = candidates.pop(0)
                    records["train"].remove(item)
                    records[target_split].append(item)
                    current += item["class_ids"].count(cls)

    missing_images = [r["image_name"] for split in records for r in records[split] if not r["source_image"].is_file()]
    if missing_images:
        raise SystemExit(f"Prepared source image missing, first examples: {missing_images[:5]}")
    if ignored_labels:
        raise SystemExit(f"Unmapped wood labels found: {dict(ignored_labels)}")

    raw_counts = {split: Counter() for split in records}
    for split, items in records.items():
        for item in items:
            for cls in item["class_ids"]:
                raw_counts[split][cls] += 1

    # Repeat only training images containing rare classes. This balances exposure
    # without copying bytes or placing any duplicate in validation/test.
    repeat_factor = {
        cls: min(8, max(1, (1000 + count - 1) // count))
        for cls, count in raw_counts["train"].items()
        if count > 0
    }

    final_counts = {split: Counter() for split in records}
    image_counts = {split: {"unique": len(items), "after_sampling": 0} for split, items in records.items()}
    for split, items in records.items():
        for item in items:
            base = Path(item["image_name"])
            factor = max((repeat_factor.get(c, 1) for c in item["class_ids"]), default=1) if split == "train" else 1
            for repeat in range(factor):
                suffix = f"__repeat{repeat}" if repeat else ""
                image_name = f"{base.stem}{suffix}{base.suffix}"
                add_hardlink(item["source_image"], OUT / "images" / split / image_name)
                label_path = OUT / "labels" / split / f"{Path(image_name).stem}.txt"
                label_path.write_text("\n".join(item["labels"]) + ("\n" if item["labels"] else ""))
                image_counts[split]["after_sampling"] += 1
                for cls in item["class_ids"]:
                    final_counts[split][cls] += 1

    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
    (OUT / "data.yaml").write_text(
        f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
    )
    manifest = {
        "task": "multi-class wood surface defect detection",
        "classes": CLASS_NAMES,
        "mapping": {
            "wood_source": WOOD_LABEL_TO_ID,
            "water_source_class_order": water_classes,
            "water_source_to_model": WATER_CLASS_TO_ID,
            "shared_class": "crack",
        },
        "split": {
            "large_scale_wood": "sha256 by image id: 80% train, 10% val, 10% test; rare classes stratified into val/test",
            "water_based_original": "sha256 by base image id: 70% train, 15% val, 15% test; augmented siblings excluded",
        },
        "class_balancing": {"method": "training-image repeat factor, max 8x", "target_boxes_per_class": 1000},
        "counts": {},
        "unmapped_labels": dict(ignored_labels),
    }
    for split in records:
        manifest["counts"][split] = {
            "unique_images": image_counts[split]["unique"],
            "images_after_sampling": image_counts[split]["after_sampling"],
            "boxes_after_sampling": sum(final_counts[split].values()),
            "boxes_per_class": {CLASS_NAMES[c]: final_counts[split].get(c, 0) for c in range(len(CLASS_NAMES))},
        }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
