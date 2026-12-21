# Matrix, compute lanes, and acceptance

## What the matrix measures

The benchmark is a comparison contract, not a gallery of favourable examples. Every registered method, from C1 through C7, L1 through L7, N1, and N9, must produce one result for every member of the untouched synthetic test split. The v2 test split contains 64 samples from 16 conditions. Consequently, the still-image matrix contains 1,024 method-sample cells. A method is incomplete if it skips a difficult condition, fails to record a deterministic empty prediction, or substitutes a showcase result for a test result.

The primary instance score called AP in this repository is the Cellpose/StarDist matching score, not COCO mean AP. At an association threshold, matched predictions are true positives and unmatched predictions and references are false positives and false negatives:

```math
AP = \frac{TP}{TP+FP+FN}.
```

The report also carries AP50 and AP75, panoptic quality and its segmentation and recognition factors, exact-boundary precision, recall and F score, instance count error, D10, D50, D90 and Sauter D32 error, and Wasserstein distance between size distributions. These are separate observations. A high boundary score cannot excuse a catastrophic merge rate, and a correct count cannot establish correct bubble sizes.

## Data flow and protected splits

`manifests/learned-dataset-v2.json` is the dataset identity used by the trained methods. It declares 384 rendered samples in 192 latent geometry groups, two appearances per group, and four disjoint surfaces: 192 training images, 64 validation images, 64 calibration images, and 64 test images. The group, not the rendered image, is the split unit. Appearance twins therefore cannot cross a boundary and inflate generalization through shared geometry.

Training reads only training and validation. Threshold and decoder selection read calibration. The test split is evaluated after those choices are frozen. `scripts/build_method_benchmark.py` joins method-specific evidence into `data/derived/method-benchmark.json`; it does not train models or invent missing rows. `scripts/build_release_report.py` then checks required fields, temporal coverage, compute evidence, model receipts, and documentation coverage. CI validates committed evidence and never regenerates canonical science.

## Compute lanes and reproducibility

The seven image-processing methods execute on CPU. Learned models use their declared native runtime: PyTorch and CUDA where the run manifest requires them, official StarDist on native Windows CPU because current TensorFlow does not provide that CUDA path there, and official foundation runtimes with immutable upstream identifiers. Each method row records the hardware lane, device, mean and p95 latency where a repeatable single-image lane exists, memory measurement kind, training duration where applicable, and artifact size and digest. A divided whole-run duration is labelled as such and is not presented as repeated inference timing.

The browser is a separate compute boundary. Precomputed replay exposes all 16 method results. Local upload execution exposes only C1, C3, C4, and the bundled light mask engine because only those implementations have a validated browser lane. C2, C5, C6, C7, and the offline learned models are never impersonated by JavaScript substitutes. This distinction is tested by the method registry, release evidence checks, and classical browser-parity evidence in `verification/classical-live-parity.json`.

## Temporal comparison

The temporal matrix contains five sequences with eight frames each for every registered method. Framewise segmentation is associated across frames by the common tracking protocol and reports IDF1, HOTA, fragmentation, event precision and recall, and optical-flow endpoint error. SAM 2.1 uses a different question: it receives exact first-frame object prompts and propagates them. Its native prompted-video result remains separate from automatic framewise discovery. A perfect identity count under a fixed prompt set does not mean the method discovered every bubble.

The encoded MP4 and WebM previews are delivery views of the same canonical PNG frames. Metrics continue to come from labels and predictions, not from compressed video pixels. The frame stack remains the scientific source because it preserves exact frame identity, truth labels, and per-frame provenance.

## Acceptance and interpretation

The controlled synthetic matrix places the confirmed ConstraintDistill selector at mean AP 0.5963, the three-member LamellaStar ensemble at 0.5186, and the fine-tuned Cellpose-SAM reference at 0.5099. ConstraintDistill entered the offline registry only after independent generation-11 development and generation-12 confirmation passed the preregistered AP, paired-bound, boundary, morphometry, topology, and condition clauses. That result is controlled synthetic evidence, not plant accuracy or a field-SOTA claim. The 0.0087 difference between LamellaStar and Cellpose-SAM remains smaller than the independently measured 0.0118 ensemble-to-ensemble spread in `verification/p1-ensemble-spread.json`. RadialLamella and LamellaRefine are retained negative studies; their failed gates are evidence rather than promoted methods.

The adjacent-domain lane uses the licensed BBBC038 nuclei set. It is valuable for testing transfer failure, but it is explicitly labelled `domain: adjacent` and cannot validate flotation froth. No openly licensed, per-bubble-annotated real froth set is included. Plant accuracy, physical size, and operational fitness remain unvalidated until a site-owned, licensed, calibrated, grouped holdout is evaluated under a predeclared protocol.

An acceptance review should therefore answer five questions in order:

1. Is every registered method-sample cell present, including failures?
2. Are split identity, decoder choice, checkpoint provenance, and compute measurements traceable?
3. Do boundary, topology, morphometry, calibration, and temporal measures tell a consistent story?
4. Are prompted, framewise, synthetic, and adjacent-domain results kept in their own lanes?
5. Does the claim remain no stronger than the protected evidence permits?

The executable checks are `tests/test_release_evidence.py`, `tests/test_method_registry.py`, `tests/test_temporal_sequences.py`, and `scripts/check_artifacts.py`. The benchmark passes only when the matrix and its scientific interpretation pass together.
