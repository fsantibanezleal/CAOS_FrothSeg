# Official Ultralytics YOLO instance segmentation

## Data conversion and model

The YOLO lane converts exact instance labels into the polygon format consumed by the official Ultralytics segmentation engine. Each connected instance contour is simplified with an epsilon proportional to perimeter, normalized by image width and height, and written as one `bubble` class polygon. Training and validation partitions are exported separately from the grouped v2 cache. The generated YAML contains the local dataset root; the source of truth remains `manifests/learned-dataset-v2.json` and the deterministic generator.

The run starts from `yolo11n-seg.pt` and uses the official Ultralytics trainer. Its fixed configuration is 20 epochs, image size 192, batch size 16, seed 20260725, deterministic execution, and CUDA device 0. Evaluation uses confidence 0.1 and IoU 0.7. Predicted masks are resized to the reference grid when needed, ordered by confidence, and converted into a non-overlapping integer label image. Instance confidences are retained for calibration evidence.

## Execution and artifacts

```powershell
./.venv-gpu/Scripts/python.exe scripts/train_yolo_seg.py --epochs 20
```

The trainer refuses CPU fallback. The recorded environment is PyTorch 2.13.0 with CUDA 12.6 and Ultralytics 8.4.106 on an NVIDIA GeForce RTX 4070 Laptop GPU. After training, checkout-specific metadata is removed from the portable checkpoint. The weight is archived, sized, and hashed; the raw duplicate is removed. `models/yolo-froth-seg-v1/run.json` records the cache digest, base model, configuration, environment, timing, memory, evaluation, and weight receipt. The canonical output directory contains masks and metrics for the 13 selected cases.

## Evidence and failure modes

On the 64-image untouched synthetic test split, mean AP is 0.2930, AP50 is 0.5766, PQ is 0.5326, and exact-boundary F is 0.9021. Canonical diagnostic AP is 0.4060. Micro evidence shows higher precision than recall: the detector can produce useful masks for detected caps while missing many reference instances. This is a different failure mechanism from watershed over-merging and must be visible in the count and recall evidence.

The detector prior is helpful for distinct objects but dense fine froth contains many small, touching caps in a single field. Resolution, confidence suppression, overlapping masks, and polygon approximation can all reduce small-object recall. A favourable mask on a detected coarse cap does not compensate for missing microbubbles when the operational quantity is a size distribution.

YOLO executes offline for canonical batch inference and every temporal frame. Temporal identity comes from the common association stage, not from a native tracker in this benchmark. The companion web exposes all precomputed YOLO cases and sequences, but the upload lane does not load Ultralytics weights or claim live YOLO inference.

## Licensing and validation

Ultralytics is distributed under AGPL-3.0 unless an applicable enterprise licence is obtained. Model quality and distribution permission are separate gates. A technically valid checkpoint cannot be embedded into a differently licensed delivery without review.

Implementation is in `data-pipeline/fslab/learning/train_yolo_seg.py`, with temporal loading in `data-pipeline/fslab/temporal_bake.py`. Evidence is checked by `tests/test_learned_artifacts.py`, `tests/test_release_evidence.py`, and the artifact contract. Applied-domain reference: Flow Measurement and Instrumentation (2026), DOI `10.1016/j.flowmeasinst.2026.103507`.
