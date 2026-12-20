# Official SAM 2.1 image and video model

## Two protocols, one frozen engine

FrothSeg uses Meta's official `facebookresearch/sam2` implementation at commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` with the official `facebook/sam2.1-hiera-tiny` checkpoint. It does not replace SAM 2.1 with the earlier browser SlimSAM experiment. Checkpoint identity, byte size, SHA-256 digest, upstream commit, parameters, runtime, and device are recorded in `models/sam2-1-hiera-tiny/run.json`.

The still-image protocol uses the official automatic mask generator with 8 points per side, 64 points per batch, predicted-IoU threshold 0.7, stability threshold 0.8, minimum region area 5, and mask-to-mask refinement enabled. It asks whether generic automatic proposals recover unprompted bubble instances.

The native video protocol asks a different question. Exact first-frame masks initialize 12 size-stratified identities and the official video predictor propagates them through later frames. It measures identity preservation after prompting, not discovery of every bubble. Framewise automatic scores and prompted propagation scores therefore remain in separate report fields and are never ranked as the same task.

## Runtime and artifacts

The recorded runtime is Python 3.12, PyTorch 2.13.0 with CUDA 12.6, and an NVIDIA GeForce RTX 4070 Laptop GPU. The 156 MB checkpoint stays in the declared Hugging Face cache and is referenced by immutable locator and digest rather than duplicated in Git. On Windows, the optional CUDA connected-components extension is disabled with `SAM2_BUILD_CUDA=0`; transformer inference remains CUDA-backed. Linux or WSL2 is the upstream-supported environment.

Still-image execution is implemented in `data-pipeline/fslab/foundation/sam2_1.py`. Native video propagation is run by `scripts/benchmark_sam2_video.py`. `data-pipeline/fslab/temporal_bake.py` keeps native prompted evidence separate from framewise association artifacts.

## Evidence and interpretation

Automatic still inference on the untouched 64-image synthetic test gives mean AP 0.1352, AP50 0.1821, PQ 0.2391, and boundary F 0.5493. Canonical diagnostic AP is 0.1742. The result has high precision for recovered instances but very low recall in dense fields, which is consistent with automatic proposals selecting a small subset of visible caps.

The native eight-frame propagation study reports mean identity IoU 0.8014 and recall at 0.5 of 0.9583 for the prompted identities. The wider temporal artifact can show IDF1 and HOTA of 1.0 because the protocol starts with a fixed set of identities and tests whether those identities persist. That number cannot be interpreted as perfect automatic segmentation or event discovery. Event precision and recall are absent for native propagation where the protocol does not define automatic births.

## Failure modes and product boundary

The general-purpose prior is not calibrated to dense fine froth. Sparse point sampling, proposal suppression, glare, low-contrast lamellae, and many small adjacent instances reduce automatic recall. Prompt propagation can preserve an initialized object while missing newly appearing bubbles or carrying an identity through a physical topology change.

The companion web replays all committed still and sequence evidence and clearly labels native prompted video. It does not download the checkpoint or run SAM 2.1 on a browser upload. Encoded sequence previews show the canonical frames; scientific measurements remain tied to frame labels and prediction artifacts.

Validation is covered by `tests/test_learned_artifacts.py`, `tests/test_temporal_sequences.py`, `tests/test_release_evidence.py`, the run manifest, and the temporal benchmark artifacts. SAM 2 is Apache-2.0. Method reference: Ravi et al. (2024), arXiv `2408.00714`.
