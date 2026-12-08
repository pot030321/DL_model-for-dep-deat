# Wood Surface Defect Detection

A 13-class object detector trained with Ultralytics YOLO11s. The trained checkpoint is included at weights/best.pt (19.2 MB). The source datasets are not stored in this Git repository; the archives were uploaded to [Google Drive](https://drive.google.com/drive/folders/1pkMOKrqTAkLXVV2GRieLdxv5JZeo0KFy).

## Classes

The model uses one shared taxonomy across Large-Scale Wood Surface Defects and Water-Based Coated Wood Defects. Only the shared class crack is merged.

1. live_knot
2. dead_knot
3. knot_with_crack
4. crack
5. resin
6. marrow
7. quartzity
8. knot_missing
9. blue_stain
10. overgrown
11. hole
12. blister (bubbles in the source paper)
13. scratch

The source-based split has 16,375 unique training images (20,028 image samples after rare-class resampling), 2,144 validation images, and 2,092 held-out test images. The test split has 4,659 boxes. The overgrown class is very rare (10 original boxes total), so its per-class score is not reliable.

## Evaluation

Held-out source test: precision 0.695, recall 0.671, mAP@0.50 0.701, mAP@0.50:0.95 0.416.

A separate clean-image check used 266 normal MVTec AD Wood images that were excluded from training. False-positive image rate by confidence threshold:

| Confidence | Images with detections |
| --- | ---: |
| 0.25 | 64.3% |
| 0.50 | 30.1% |
| 0.65 | 11.3% |
| 0.75 | 1.5% |
| 0.85 | 0% |

Inference defaults to 0.75 as a conservative starting point for clean images. This reduces false alarms but can lower recall; choose a lower threshold when recall matters more and validate on images from the target camera/domain. The clean MVTec images are a domain-shift check, not a labeled defect test.

Full per-class test metrics are in metrics/source_test.json. The confidence sweep is in metrics/normal_clean_images.json.

## Run inference

Install the packages in requirements.txt, then run from this directory:

    python predict.py --source /path/to/image-or-folder --device 0

For CPU inference, use --device cpu. Set a different confidence with --conf, for example --conf 0.50. Predictions are written under runs/predict/wood_defects.

## Rebuild the dataset and train

The dataset folders are excluded from Git because they contain many images. Download and reassemble the dataset files from the Drive folder linked above. The water-based source archive must be available as source_data/OriginalDataset.zip.

1. Build base source images:

       python prepare_source_images.py --data-root source_data --output source_yolo

2. Map both datasets to the shared 13-class taxonomy and create source-level train/validation/test splits:

       python prepare_multiclass_dataset.py --data-root source_data --source-yolo source_yolo --output data

3. Train from the pretrained YOLO11s checkpoint:

       python train.py --data data/data.yaml --epochs 35 --imgsz 768 --batch 24 --device 0

The splits keep source images and transformed siblings together; only the training split is resampled. The MVTec normal images are used only for the separate false-positive check.

## Dataset sources

- [Large-Scale Wood Surface Defects (Zenodo)](https://zenodo.org/records/4694695)
- [Water-Based Coated Wood Defects (Zenodo)](https://zenodo.org/records/15679291)
- [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)

See the source dataset licenses before redistributing the datasets or model outputs.
