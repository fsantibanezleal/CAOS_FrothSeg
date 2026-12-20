# InstanceVector fixed mechanism, development, and confirmation protocol

Status: frozen before any N4 target oracle, model construction, generation-4 archive, or CUDA operation.  
Candidate: N4 InstanceVector.  
Scope: controlled synthetic instance-segmentation evidence only; no plant-domain or universal claim.

## 1. Rationale after the N3 null

N3 established that substituting an exact seam field can improve AP and merge/split counts while leaving exact-pixel boundary F unchanged or slightly worse. N4 therefore does not add another seam residual. It predicts instance ownership directly through horizontal and vertical displacement fields, following the instance-rich representation introduced by HoVer-Net ([Graham et al.](https://arxiv.org/abs/1812.06499)), plus foreground, signed boundary distance, and centre confidence. The source image and the frozen published N1 fields are inputs; no N1 parameter is updated.

The hypothesis is narrow: centroid-relative displacement gradients can separate touching convex froth caps without asking a boundary probability map to carry both contour placement and instance identity. This is a sibling candidate, not a relabel of N1, N2, or N3.

## 2. Protected surfaces and ordering

The working matrix remains train 192, validation 64, and calibration 64. Consumed test data and reserve generations are forbidden. N3 generation 3 remains N3-owned even though unopened and cannot be reused.

Before any N4 CUDA initialization, a new age-encrypted generation-4 archive is created under `$CAOS_TRAINING_ROOT/n4-instance-vector`. It contains 16 conditions, 8 independent geometry groups per condition, and 2 appearances per group: 128 groups and 256 images. Geometry seeds start at 6,000,000. The private identity is held outside the study output. Sample ids, group ids, geometry seeds, and appearance seeds must have zero overlap with working data and generations 1, 2, and 3. Ciphertext, generator contract, comparator bindings, and overlap proofs are atomically sealed before the mechanism oracle.

The fixed order is: seal generation 4; run the CPU target oracle; if it passes, run CUDA smoke; train seed 20261220; apply the sentinel; train seeds 20261221 and 20261222 only if the sentinel passes; freeze calibration; run one development comparison; burn and open generation 4 once only if development passes.

## 3. Pre-GPU target oracle

The oracle uses one appearance from each of the 32 calibration groups. It substitutes exact targets for foreground, normalized horizontal and vertical displacement to the instance centroid, signed distance to the nearest instance boundary, and centre confidence. It uses the fixed decoder and grid declared below. It does not train a parameter and does not read validation, test, reserve, or confirmation content.

The mechanism passes only if all clauses hold against reproduced N1 on the same representatives:

1. mean AP is strictly greater by more than 0.05;
2. exact-pixel boundary F is not lower;
3. fine-froth mean merges are lower;
4. coarse-froth mean splits are lower;
5. d32 relative error and BSD Wasserstein distance are not worse.

Failure is an immutable N4 mechanism null and stops before CUDA.

## 4. Frozen model and decoder

The model is a three-level residual encoder-decoder with 32 base channels and five output fields: foreground logit, horizontal displacement, vertical displacement, signed-boundary-distance logit, and centre logit. Input channels are grayscale plus the four frozen N1 ensemble fields. The displacement targets are clipped to `[-1, 1]` after division by 96 pixels. No augmentation is used.

Each member trains for at most 100 epochs with AdamW, learning rate `2e-4`, weight decay `1e-4`, batch size 8, deterministic epoch order `default_rng(seed + epoch)`, and composite validation-loss checkpoint selection with the first epoch winning ties. Loss weights are foreground 1, displacement 4, signed boundary 2, centre 2, and displacement-gradient consistency 1. These values and the architecture cannot change after the oracle.

The decoder thresholds are selected once on calibration from the Cartesian grid: foreground `{0.5, 0.6}`, centre `{0.10, 0.15, 0.20}`, boundary magnitude `{0.10, 0.20}`, minimum centre distance `{2, 3}`, displacement-gradient threshold `{0.20, 0.30}`, and minimum instance size `{5, 8}`. Lexicographic first maximum mean AP wins ties. The seed-one sentinel requires mean calibration AP at least 0.50 and no zero-instance group.

## 5. Development and confirmation admission

Development evaluates N4, frozen N1, and the official fine-tuned Cellpose-SAM checkpoint on every identical validation case with exact shared failure rows and native frozen decoders. N4 passes only if mean AP exceeds the stronger comparator by more than 0.03744; both 10,000-resample paired group-bootstrap lower bounds are above zero; exact boundary F, d32 error, BSD distance, fine merges, and coarse splits are no worse than each comparator; and no condition loses more than 0.05 AP. Bootstrap seed is 2026122003.

Confirmation evaluates all three arms exactly once on every generation-4 image after an atomic spent transition and permanent access claim. It passes only if the lower 95 percent AP-delta bound exceeds 0.011828125 against Cellpose-SAM and zero against N1, mean AP exceeds both, all boundary/size/topology preservation clauses hold, and every condition is retained. Bootstrap seed is 2026122004. Infrastructure failure after burn consumes the surface and is retained without a verdict.

If every clause passes, the permitted statement is limited to an improvement on the controlled synthetic generation-4 protocol. The method may then be promoted by its scientific name in the registry and technical evidence. Internal candidate language is never reader-facing. Anything else is a retained negative result and triggers a separately preregistered candidate.
