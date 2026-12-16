# RadialLamella confirmatory protocol

Status: pre-run protocol. No result from this candidate or an untouched reserve slice was read when this file was written.

## Question

Can a star-convex radial proposal head on the published LamellaStar encoder improve dense froth instance separation beyond the published three-member LamellaStar ensemble, without choosing a winner on the held-out test?

This is a sibling research method, `N2 RadialLamella`, not a redefinition of N1. The published N1 checkpoints, test result, and null findings remain unchanged.

## Sources and mechanism

- StarDist: Schmidt et al., MICCAI 2018, DOI `10.1007/978-3-030-00934-2_30`, radial distances and polygon non-maximum suppression.
- CPP-Net: Chen et al., IEEE TIP 2023, arXiv `2102.06867`, context-aware polygon proposals for crowded instances.
- LamellaStar: the in-repository gated encoder and lamella-boundary representation in `data-pipeline/fslab/learning/multitask_models.py`.

RadialLamella keeps the N1 gated encoder/decoder topology. Its output is foreground, boundary, center objectness, and 32 radial distances. Candidate polygons originate at local center maxima and are suppressed by mask IoU NMS. This directly tests the deferred B-2 mechanism recorded before this implementation in the CAOS_MANAGE FrothSeg research dossier.

## Data discipline

- Training, development, and post-processing selection use only the already-observed `train`, `validation`, and `calibration` partitions of `data/cache/learned-v2-192.npz`.
- The consumed 64-image synthetic test and both BBBC038 surfaces are forbidden for architecture or threshold selection.
- Three paired seeds are fixed: `20260725`, `20260726`, `20260727`.
- Training budget is fixed at 120 epochs, batch 8, base channels 24, AdamW learning rate `8e-4`, no augmentation, best validation-loss checkpoint.
- Ensemble rule is fixed to arithmetic mean of logits.
- Development calibration grid is fixed in `experiment.py`; no grid is changed after results are read.
- Development is a gate, not confirmation. If the gate fails, no reserve is read and the verdict is `null-development`.
- If the development gate passes, the frozen ensemble and calibration are evaluated once against the frozen published N1 ensemble on untouched generation-2 reserve slice `l2`. The ledger must be updated atomically with that read. No other candidate may be scored on `l2` in this study.

## Fixed gates

All development clauses must pass:

1. ensemble validation mean AP exceeds the reproduced N1 ensemble value by more than `0.03744`;
2. mean merges on `fine-froth` are below the reproduced N1 ensemble;
3. mean splits on `coarse-froth` are below the reproduced N1 ensemble;
4. no condition loses more than `0.05` mean AP relative to N1.

Only after all four pass is `l2` opened. Confirmation requires:

1. group-paired mean AP delta over N1 is positive;
2. the two-sided 95 percent group-bootstrap interval excludes zero;
3. observed mean AP delta is at least the `l2` resolvable floor, `0.0175`;
4. the fine-froth merge and coarse-froth split directions remain improved.

Anything else is a null. A synthetic confirmation is not a plant-domain or state-of-the-art claim. A result may be described publicly as a controlled synthetic benchmark improvement only if every confirmation clause passes. Real flotation accuracy remains unmeasured until a redistributable, provenance-complete, instance-mask-labelled froth surface exists.

## Resource and recovery contract

- CUDA is mandatory; CPU fallback is forbidden.
- One output directory per seed contains an epoch checkpoint, best checkpoint, history, environment, and input hashes.
- A resumed run must match the complete optimization configuration.
- Training data, checkpoints, model outputs, and experiment evidence live under `$CAOS_TRAINING_ROOT/frothseg-radial-lamella`; only compact evidence approved after validation may enter the repository. `$CAOS_TEMP_ROOT` is restricted to disposable tooling and transient non-training files. On the current workstation those environment roots are provisioned outside the source checkout according to the repository operating instructions.

