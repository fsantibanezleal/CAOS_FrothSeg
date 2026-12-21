# Official StarDist 2D

## Representation

StarDist models an instance as a star-convex polygon. For each candidate centre, the network predicts object probability and distances along a fixed set of radial directions. Non-maximum suppression chooses compatible polygons. This representation avoids a separate watershed marker stage and is effective when each object is visible from an internal centre along its rays.

FrothSeg uses the official `stardist==0.9.2` and CSBDeep implementation. The fixed configuration has 32 rays, grid 2 by 2, one input channel, a two-level U-Net with 24 base filters, 192 by 192 patches, batch size 4, learning rate 0.0003, 12 epochs, and 24 steps per epoch. Input intensity is normalized with the first and 99.8th percentiles. Probability and non-maximum-suppression thresholds are optimized on every second calibration image and then frozen before test evaluation.

## Training and platform boundary

```powershell
./.venv-gpu/Scripts/python.exe -m fslab.learning.train_stardist `
  --cache data/cache/learned-v2-192.npz `
  --output models/stardist-froth-v1 `
  --epochs 12 --steps-per-epoch 24
```

Official TensorFlow 2.21 on native Windows is CPU-only. The run therefore records `device: CPU` and must not be described as GPU training. Linux or WSL2 uses the separately declared TensorFlow environment when CUDA execution is required. The repository does not replace the official engine with a local PyTorch lookalike to obtain a different device label.

`models/stardist-froth-v1/run.json` binds the dataset cache digest, software versions, configuration, calibrated thresholds, duration, memory measurement, selected weights, and complete evaluation. The model directory also retains official configuration and TensorBoard event history. `data/derived/learned/stardist-froth-v1` contains canonical prediction masks and their metrics for static replay.

## Evidence and failure modes

The untouched synthetic test result is mean AP 0.1119, AP50 0.3473, PQ 0.3242, and boundary F 0.7104. Canonical diagnostic AP is 0.1204. The low score is retained rather than hidden. It shows that an official and widely used instance representation does not automatically transfer to dense synthetic froth under this limited training budget and configuration.

Star-convex geometry is a meaningful constraint. Strongly truncated edge instances, concave caps, and shapes with an unreliable centre can be represented poorly. A fixed 32-ray polygon also trades contour detail for compactness. Dense fine froth challenges centre separation and non-maximum suppression; glare can create misplaced probability peaks. Review count error and size-distribution distance in addition to polygon overlap.

The temporal lane applies StarDist independently to every canonical frame and then uses the common identity association. It does not make StarDist a video model. The companion web replays these precomputed outputs for every selected case and sequence. It does not execute official TensorFlow in the browser upload lane.

The implementation entry point is `data-pipeline/fslab/learning/train_stardist.py`; temporal loading is in `data-pipeline/fslab/temporal_bake.py`. Registry, run, and release checks are exercised by `tests/test_learned_artifacts.py`, `tests/test_release_evidence.py`, and `tests/test_temporal_sequences.py`. StarDist and CSBDeep are BSD-3-Clause. Method reference: Schmidt et al. (2018), DOI `10.1007/978-3-030-00934-2_30`.
