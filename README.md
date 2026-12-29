# CT Pipeline · From YOLO detections to 3D surfaces

**English** · [简体中文](README.zh-CN.md)

Run a trained YOLO detector on a NIfTI CT volume, combine detections across slices, and export a segmentation mask and an STL surface. **Swap the detector by changing its checkpoint and input profile.** The segmentation and reconstruction code stays the same.

The CLI supports three-channel Ultralytics `detect` checkpoints (`.pt`) with axis-aligned boxes, one target class per run. You can stop after detection, prompt SAM ViT-B with boxes, or add a foreground point from PointUNet. Reference labels are optional and used only for scoring.

```mermaid
flowchart LR
    CT["NIfTI CT"] --> P["Window, channels and tiles"]
    P --> Y["YOLO"]
    Y --> F["Optional second pass and cross-slice filtering"]
    F --> B["Slice boxes"]
    B --> S["SAM ViT-B"]
    B --> U["Optional PointUNet"]
    U --> S
    S --> M["Mask refinement"]
    M --> N["NIfTI masks"]
    M --> T["STL in mm"]
```

[Check the results without a CT scan](#verify-the-repository) · [How the stages work](docs/architecture.md) · [Sources](NOTICE.md)

## Quick start

Run from the repository root with Python 3.12 in a virtual environment. Bring your own CT and trusted local weights. The example paths assume `data/`, `models/` and `runs/` sit beside the repository. Each output directory must be new and outside the repository. The default device is CPU.

```sh
python -m pip install -r requirements/inference.txt
python -m ct_pipeline --help
```

**1. Check the detector first.** Inspect the boxes in `volume_001/detections.json` before adding segmentation.

```sh
python -m ct_pipeline --ct ../data/scan.nii.gz --weights ../models/best.pt --config configs/renal_yolo11.json --out ../runs/detection
```

**2. Add segmentation and reconstruction.** For box-only SAM, omit `--point`. If you have no SAM weights, the detection command above is sufficient.

```sh
python -m ct_pipeline --ct ../data/scan.nii.gz --weights ../models/best.pt --config configs/renal_yolo11.json --sam ../models/sam_vit_b_01ec64.pth --point ../models/point_unet.pt --out ../runs/full
```

- Use `--class-id` to select the detector class. Set `label_id` in the profile to the corresponding reference label value.
- Add `--gt ../data/label.nii.gz` for scoring. For multiple scans, list files after `--ct` and supply labels in the same order after `--gt`.
- Use `--device cuda:0` with a compatible GPU environment. If spatial units are unknown, verify the voxel scale before using `--assume-mm`.

## Match the profile to training

| Profile | Model input | Default inference |
|---|---|---|
| [Renal YOLO11](configs/renal_yolo11.json) | Native array order, three adjacent slices, −200 to 300 HU | Overlapping 256 × 256 tiles, selective second pass and track filtering |
| [KiTS YOLOv8](configs/kits_yolov8.json) | RAS orientation, one grayscale slice repeated across three channels, −160 to 240 HU | Full slice, no second pass or track filtering |

Match the intensity window, orientation, channel order, class and crop geometry to the training export. A checkpoint alone cannot tell you all of these choices. For a different backend, implement [`Detector.predict`](ct_pipeline/detect.py) and pass it to [`run_case`](ct_pipeline/__main__.py).

Each run records the profile and checkpoint hashes in `run.json`. Each volume has a numbered directory containing detections and, when enabled, prompts, `raw.nii.gz` and `refined.nii.gz` in the input CT geometry. A nonempty mask produces `surface.stl` unless `--no-mesh` is set. Optional metrics appear in `summary.json`.

## Evidence and limits

**Portable CLI.** Both YOLOv8n and YOLO11s-P2 completed detection, point prompting, SAM segmentation, STL export and scoring on the same seven-slice CT excerpt on CPU. This checks interoperability. Performance on new scans and datasets remains unmeasured.

**Historical renal tumor experiment.** The AIE3005 case study used YOLO11s-P2 V14 weights provided by Y. Xia. The original pipeline was evaluated on 611 slices from eight RCC-AID patients, including 129 positive slices. These patients were used for model selection and tuning. The figures below describe that development cohort only.

| Historical stage | Matched positive slices | False-positive boxes | Recall | Precision |
|---|---:|---:|---:|---:|
| First pass | 96 / 129 | 113 | 74.42% | 45.93% |
| Selective second pass | 106 / 129 | 213 | 82.17% | 33.23% |
| Final track filtering | 106 / 129 | 27 | 82.17% | 79.70% |

Final F1 was **80.92%**. Pooled Dice was **0.8630**, while mean patient 3D Dice was **0.6701**. The system detected only 2 of 13 positive slices with fewer than 256 tumor pixels. The next experiment should isolate the effect of retaining these small cross-sections during training.

[Detection stages](results/detection_summary.csv) · [Segmentation controls](results/segmentation_summary.csv) · [Results by slice area](results/dev8_slice_area.csv) · [Training counts](results/training/positive_counts.csv)

## Verify the repository

No scans or model files are needed. The first command uses only the standard library to recalculate metrics from the published counts. The second uses the installed dependencies to test preprocessing, filtering, coordinate transforms, scoring and mesh export on synthetic inputs.

```sh
python -B tools/check_results.py
python -B -m unittest discover -s integration -v
```

The public repository contains the portable inference code and aggregate historical results. The original training materials, scans, annotations, checkpoints and patient-level outputs are excluded. Reproducing the original experiment requires additional inputs.

[Case study](docs/architecture.md) · [Data and model sources](NOTICE.md) · [Integration guide (中文)](docs/pipeline.md) · [Next experiments (中文)](docs/roadmap.md) · [Training counts (中文)](docs/training-data.md)

For research and coursework only. Clinical use has not been validated.
