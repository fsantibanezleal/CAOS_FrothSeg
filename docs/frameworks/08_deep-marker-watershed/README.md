# Deep-marker watershed

## Method and implementation

The deep-marker watershed implementation learns the three dense fields needed by a deterministic instance decoder: foreground support, lamella boundary probability, and normalized interior distance. It is an in-repository PyTorch implementation of the method family, not a claim of source-code identity with unavailable paper code.

The network is a three-level U-Net. Two convolution, batch-normalization, and SiLU operations form each block. Max pooling produces 16, 32, and 64 channel encoder stages, transposed convolutions restore resolution, and skip connections preserve local detail. A final 1 by 1 convolution emits three logits. Training targets are derived from exact instance labels. Foreground is the nonzero label support. Boundary is the dilated label discontinuity restricted to foreground. Euclidean distance is measured inside boundary-eroded instances and normalized by its 99th positive percentile.

At inference, sigmoid probabilities feed the shared marker decoder. Foreground thresholding defines the watershed mask. Peaks of the learned distance multiplied by one minus boundary probability define candidate markers. Boundary evidence suppresses invalid peaks. The decoder then floods the surface `boundary - distance` inside the foreground mask. Decoder thresholds and minimum marker distance are selected on calibration only and stored in the run manifest.

## Training and artifacts

```powershell
./.venv-gpu/Scripts/python.exe -m fslab.learning.train_multitask `
  --method deep_marker_watershed --cache data/cache/learned-v2-192.npz `
  --output models/deep-marker-watershed-v1 --device cuda
./.venv-gpu/Scripts/python.exe -m fslab.learning.export_multitask `
  --model models/deep-marker-watershed-v1
```

The recorded run uses seed 20260725, 16 epochs, learning rate 0.0008, base width 16, and batch size 8 on an NVIDIA GeForce RTX 4070 Laptop GPU. The cache digest binds the run to the grouped v2 dataset. The model directory contains the configuration, selected decoder, evaluation, archived weights, ONNX export, and parity evidence. The ONNX result must agree with native PyTorch within the recorded numerical tolerance before it is accepted for portable inference.

## Evidence and limits

On the 64-image untouched synthetic test split, mean AP is 0.3247, AP50 is 0.5990, PQ is 0.5694, and exact-boundary F is 0.9453. The 13-case canonical diagnostic AP is 0.3769. These figures are properties of the controlled generator and split. They do not establish plant accuracy.

The method is especially sensitive to marker count. Smooth distance fields can miss fine caps and merge them; noisy peaks can split coarse caps. A sharp boundary map does not repair a missing marker. Inspect the per-condition robustness, merge and split counts, size-distribution error, and calibration alongside AP. Temporal evidence uses framewise predictions plus common IoU association, not a recurrent model.

The offline implementation is available in replay for all selected cases and sequences. It does not run in the browser upload lane. That lane does not substitute a JavaScript method with the same label.

Primary implementation points are `data-pipeline/fslab/learning/multitask_models.py`, `data-pipeline/fslab/learning/train_multitask.py`, and `data-pipeline/fslab/learning/export_multitask.py`. Validation is covered by `tests/test_multitask_models.py`, `tests/test_learned_artifacts.py`, `tests/test_release_evidence.py`, and `models/deep-marker-watershed-v1/onnx-parity.json`. Architectural provenance: Chemical Engineering Research and Design (2024), DOI `10.1016/j.cherd.2024.07.041`.
