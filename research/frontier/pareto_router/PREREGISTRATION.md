# ParetoRouter working-data mechanism protocol

Status: frozen before the first N8 working-arm materialization, router fit, or protected-surface creation.
Candidate: N8 ParetoRouter truth-free case router.

## 1. Motivation and scientific boundary

N7 MorphAffinity found a mask-changing arm with mean calibration AP `0.594265625`, above N1 at
`0.53078125` and Cellpose-SAM at `0.515703125`, but no fixed configuration simultaneously preserved
d32 error, bubble-size-distribution distance, fine-froth merges, and the N1 condition floor. A
truth-guided feasibility calculation over the frozen N1, Cellpose-SAM, and containment-0.9
MorphAffinity outputs found a partition that satisfies the calibration clauses. That calculation is an
upper bound, not performance evidence. N8 tests whether a router using only observable image and
prediction evidence can recover a passing partition without truth or protected metadata.

N8 is a selective ensemble over frozen implementations, not a new segmentation backbone. It cannot
reuse or open N7 generations 7 or 8, cannot establish plant accuracy, and cannot enter the product
registry from working-data evidence. Its first gate is a group-cross-fitted mechanism test on the 320
working cases. A failure stops N8 before any protected surface is created.

## 2. Frozen arms and repair

The arms are native N1, official fine-tuned Cellpose-SAM, and MorphAffinity repair at containment
threshold `0.9`. MorphAffinity is produced from the frozen N5 AffinityGraph mask and the frozen
Cellpose-SAM mask. It may merge N5 fragments associated with the same Cellpose-SAM instance but may
not add or remove foreground pixels. All weights, decoder code, runtime packages, input bytes, repair
code, and working-cache identities are bound in the working-arm manifest.

## 3. Permitted inference features

The router may use normalized image quantiles, mean, variance, dark and glare fractions, gradient
statistics, Laplacian focus, and entropy. For each arm it may use inference-failure state, count,
foreground fraction, predicted d10/d50/d90/d32, diameter coefficient of variation, and image-gradient
support at predicted boundaries. Between each arm pair it may use relative count and d32 disagreement,
foreground IoU, and boundary IoU.

Truth masks, truth-derived metrics, sample IDs, group IDs, condition IDs, generation identifiers,
geometry or appearance seeds, generator specifications, and protected-surface metadata are prohibited
in the inference vector. Group IDs are used only to enforce disjoint cross-fitting. Truth-derived
metrics are training targets only and are unavailable to inference and arm selection.

## 4. Router and cross-fitting

The multi-task model has two width-64 SiLU layers and one output for each of six metrics for each arm:
AP, exact-boundary F, d32 relative error, BSD distance, merges, and splits. Three deterministic members
use seeds `2027010801`, `2027010802`, and `2027010803`, 300 full-batch AdamW epochs, learning rate
`0.002`, and weight decay `0.0001`. Inputs and targets are standardized from the training fold only.

Five deterministic folds are assigned by a SHA-256 hash of group ID. A group is wholly inside one
fold, and each case is routed only by members trained without its group. The arm utility is

```math
u = \widehat{AP} + 0.20\widehat{F}_{\partial} - 1.50\widehat{e}_{d32}
    - 0.25\widehat{W}_{BSD} - 0.003\widehat{m} - 0.03\widehat{s}.
```

All three members must choose the same arm. Member disagreement, a malformed feature vector, a
non-finite prediction, or any required-arm inference failure closes to N1 and records the reason.
Every case remains in the denominator through the existing finite failure-row contract.

## 5. Working mechanism gate

All 320 train, validation, and calibration cases are retained. Their selected predictions are scored by
the common instance-metric implementation. The gate passes only when mean AP is strictly greater than
the stronger native comparator plus `0.03`; exact-boundary F is no worse than both comparators; d32
error and BSD distance are no worse than both; fine-froth merges and coarse-froth splits are no worse
than both; and every registered condition is within `0.05` AP of both comparators. The full report and
its SHA-256 seal are terminal for this fixed router. Failure prohibits protected evaluation.

## 6. Protected-evidence boundary

No protected-surface builder or opener is part of this implementation. Only a passed, authenticated
cross-fitted mechanism report may authorize a later separately reviewed protocol. Such a protocol must
freeze the trained router first, create independent generation-9 development and generation-10
confirmation surfaces from CSPRNG plans, use distinct owner-only age identities, bind the complete
execution closure, and retain one-use burns and failure evidence. N7 generations 7 and 8 remain sealed
and are neither opened nor used for overlap inspection. Passing N8 would support only a controlled
synthetic claim until real, licensed, physically calibrated froth evidence exists.
