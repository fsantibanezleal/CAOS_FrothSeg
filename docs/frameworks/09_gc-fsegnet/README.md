# GC-FSegNet reimplementation

## Method and implementation

GC-FSegNet is a clean-room global-context froth segmenter inspired by the published architecture family. It shares the common foreground, boundary, and distance target contract with the deep-marker model but has a distinct computation graph. The distinction is executable and tested; the repository does not present two names for one U-Net.

The encoder begins with local 16-channel and 32-channel convolution blocks. A context path applies dilation 2 and dilation 4 at the bottleneck to enlarge the receptive field without adding another spatial downsampling stage. Global average pooling drives a squeeze-and-excitation gate over the 64-channel context tensor. Transposed convolutions then restore resolution and fuse context with the two local skip maps. A final 1 by 1 convolution emits foreground, lamella-boundary, and normalized-distance logits.

The shared decoder locates peaks on learned distance after boundary suppression and floods `boundary - distance` within thresholded foreground. This provides a controlled comparison: L2 and GC-FSegNet differ in representation, while target construction, calibration surface, instance decoder, dataset, and evaluation remain aligned. Thresholds are selected on calibration, not on the test split.

## Training and reproducibility

```powershell
./.venv-gpu/Scripts/python.exe -m fslab.learning.train_multitask `
  --method gc_fsegnet --cache data/cache/learned-v2-192.npz `
  --output models/gc-fsegnet-v1 --device cuda
./.venv-gpu/Scripts/python.exe -m fslab.learning.export_multitask `
  --model models/gc-fsegnet-v1
```

The committed run fixes seed 20260725, 16 epochs, learning rate 0.0008, base width 16, and batch size 8. It records PyTorch 2.13.0 with CUDA 12.6 on an NVIDIA GeForce RTX 4070 Laptop GPU. The run manifest binds the cache digest, selected checkpoint, decoder parameters, environment, duration, memory, and held-out evaluation. The model release includes an ONNX export and parity receipt so a consumer cannot silently switch numerical engines.

## Evidence and interpretation

The 64-image untouched synthetic test result is mean AP 0.3190, AP50 0.5958, PQ 0.5582, and boundary F 0.9356. Canonical diagnostic AP over the 13 selected cases is 0.3762. The result is close to deep-marker watershed and remains below the strongest reproduced methods. Its value is a distinct, executable global-context baseline and a controlled negative result, not an unsupported performance claim.

The enlarged receptive field can stabilize large-scale foreground support, but it does not guarantee correct instance markers. Glare can dominate the pooled context gate. Coarse or truncated caps can have weak centres, while dense fine froth can require local separation evidence that a broad context representation smooths away. Review condition-level AP, merge and split counts, boundary evidence, and morphometry together.

This method is trained and evaluated offline. All precomputed cases and sequences are available to the companion workbench. The browser upload lane does not execute GC-FSegNet and does not present a lightweight surrogate under its name. Temporal scores are produced by independent framewise inference followed by the common association protocol.

Implementation resides in `data-pipeline/fslab/learning/multitask_models.py`, training in `data-pipeline/fslab/learning/train_multitask.py`, and export in `data-pipeline/fslab/learning/export_multitask.py`. `tests/test_multitask_models.py` asserts the graph is distinct, while `tests/test_learned_artifacts.py` and `tests/test_release_evidence.py` validate registry and artifact coverage. Architectural provenance: Minerals (2025), DOI `10.3390/min15121301`. The repository code is Apache-2.0; the citation supports the architecture family, not source equivalence.
