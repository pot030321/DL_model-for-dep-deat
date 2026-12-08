#!/usr/bin/env python3
"""Download the public wood mirror and extract base YOLO images for remapping."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent


def bucket(key, mod):
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) % mod


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "source_data")
    parser.add_argument("--output", type=Path, default=ROOT / "source_yolo")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    data = args.output.resolve()
    for split in ("train", "val"):
        (data / "images" / split).mkdir(parents=True, exist_ok=True)
        (data / "labels" / split).mkdir(parents=True, exist_ok=True)

    ds = load_dataset(
        "iluvvatar/wood_surface_defects",
        split="train",
        cache_dir=str(data_root / "hf_cache"),
    )
    counts = {s: {"images": 0, "boxes": 0} for s in ("train", "val")}
    for i, row in enumerate(ds):
        image_id = str(row["id"])
        split = "val" if bucket("wood:" + image_id, 10) == 0 else "train"
        image_name = f"wood_{image_id}.jpg"
        row["image"].convert("RGB").save(
            data / "images" / split / image_name,
            format="JPEG", quality=95, optimize=True,
        )
        lines = []
        for obj in row["objects"]:
            bb = obj.get("bb", [])
            if len(bb) != 4:
                continue
            cx, cy, bw, bh = map(float, bb)
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (data / "labels" / split / f"wood_{image_id}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else "")
        )
        counts[split]["images"] += 1
        counts[split]["boxes"] += len(lines)
        if (i + 1) % 2000 == 0:
            print(f"wood {i + 1}/{len(ds)}", flush=True)

    water_zip = data_root / "OriginalDataset.zip"
    if not water_zip.is_file():
        raise SystemExit(f"Missing water-based archive: {water_zip}")
    with zipfile.ZipFile(water_zip) as z:
        image_names = [
            n for n in z.namelist()
            if n.startswith("OriginalDataset/Images/") and n.lower().endswith(".jpg")
        ]
        for name in image_names:
            stem = Path(name).stem
            split = "val" if bucket("water:" + stem, 5) == 0 else "train"
            image_name = f"water_{stem}.jpg"
            (data / "images" / split / image_name).write_bytes(z.read(name))
            label_member = f"OriginalDataset/Labels/{stem}.txt"
            raw = z.read(label_member).decode("utf-8", "replace") if label_member in z.namelist() else ""
            lines = []
            for line in raw.splitlines():
                parts = line.split()
                if len(parts) == 5:
                    try:
                        cx, cy, bw, bh = map(float, parts[1:])
                    except ValueError:
                        continue
                    lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (data / "labels" / split / f"water_{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else "")
            )
            counts[split]["images"] += 1
            counts[split]["boxes"] += len(lines)

    (data / "data.yaml").write_text(
        f"path: {data}\ntrain: images/train\nval: images/val\nnames:\n  0: defect\n"
    )
    (data / "manifest.json").write_text(json.dumps({
        "task": "base source images for 13-class remapping",
        "split": "deterministic image-level SHA-256 split",
        "counts": counts,
    }, indent=2) + "\n")
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
