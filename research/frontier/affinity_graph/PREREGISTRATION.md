# AffinityGraph fixed mechanism, development, and confirmation protocol

Status: frozen before any N5 target oracle, model construction, generation-5 archive, or CUDA operation.
Candidate: N5 AffinityGraph.
Scope: controlled synthetic instance-segmentation evidence only; no plant-domain or universal claim.

## 1. Rationale after the N4 null

N4 showed that exact centroid-relative displacement, signed distance, and centre targets do not survive its fixed marker-and-watershed decoder: all six mechanism clauses failed. N5 removes global centre estimation from the representation. It predicts whether each foreground pixel belongs to the same instance as its right and lower neighbours. Thresholded local affinities form an undirected pixel graph; connected components define instances. This follows the general discriminative principle that instance separation can be represented by local membership relations rather than a fixed number of semantic classes.

The hypothesis is narrow: local same-instance affinities can preserve thin lamella separations without requiring centroid geometry, star convexity, prompts, or a learned instance count. The source image and four frozen N1 fields are inputs. N1 parameters never update. AffinityGraph is a new sibling candidate, not a revision or relabel of the failed N3 or N4 mechanisms.

## 2. Protected surfaces and fixed order

The working matrix remains train 192, validation 64, and calibration 64. Consumed test data and every reserve or prior confirmation generation are forbidden. Generations 3 and 4 remain owned by their candidates and cannot be reused even though they are unopened.

Before an N5 oracle or CUDA initialization, a new age-encrypted generation-5 archive is created under `$CAOS_TRAINING_ROOT/n5-affinity-graph`. It contains 16 conditions, 8 independent geometry groups per condition, and 2 appearances per group: 128 groups and 256 images. Geometry seeds start at 7,000,000. Sample, group, geometry-seed, and appearance-seed overlap with working data and generations 1 through 4 must be zero. Ciphertext, generator contract, comparator bindings, and overlap proofs are atomically sealed before the oracle. The private age identity remains outside the study output.

The fixed order is: seal generation 5; run the CPU exact-target oracle; if it passes, run CUDA smoke; train seed 20261230; apply the sentinel; train seeds 20261231 and 20261232 only if the sentinel passes; freeze calibration; run one development comparison; burn and open generation 5 once only if development passes.

## 3. Pre-GPU exact-target oracle

The oracle uses one appearance from each of the 32 calibration groups. For every pixel it substitutes exact foreground, exact right-neighbour same-instance affinity, and exact lower-neighbour same-instance affinity. An edge is positive only when both endpoint pixels have the same nonzero instance identifier. The fixed graph decoder is applied without training.

The mechanism passes only if all clauses hold against reproduced N1 on the same representatives:

1. mean AP is strictly greater by more than 0.05;
2. exact-pixel boundary F is not lower;
3. fine-froth mean merges are lower;
4. coarse-froth mean splits are lower;
5. d32 relative error is not worse;
6. BSD Wasserstein distance is not worse.

Failure is an immutable N5 mechanism null and stops before CUDA. Passing establishes only that the representation and decoder can express the required separations; it does not establish that a learned model can predict them.

## 4. Frozen model, objective, and decoder

The model is a three-level residual encoder-decoder with 32 base channels and three output logits: foreground, right affinity, and down affinity. Its five inputs are grayscale plus the four frozen N1 ensemble fields. No augmentation is used. Each member trains for at most 100 epochs with AdamW, learning rate `2e-4`, weight decay `1e-4`, batch size 8, deterministic epoch order `default_rng(seed + epoch)`, and composite validation-loss checkpoint selection with the first epoch winning ties.

The loss is foreground binary cross entropy with weight 1, right/down affinity binary cross entropy over valid endpoint pairs with combined weight 4, and an affinity-boundary consistency term with weight 1. The consistency term penalizes high affinity where the foreground target changes and low affinity inside an instance. These values and the architecture cannot change after the oracle.

The decoder thresholds foreground, admits right and down edges only when their sigmoid affinity exceeds the selected threshold and both endpoints are foreground, computes undirected connected components, removes components below the minimum size, and relabels consecutively. The calibration grid is foreground threshold `{0.5, 0.6}`, affinity threshold `{0.5, 0.6, 0.7}`, and minimum instance size `{5, 8}`. Lexicographic first maximum mean AP wins ties. The seed-one sentinel requires mean calibration AP at least 0.50 and no zero-instance group.

## 5. Development and confirmation admission

Development evaluates N5, frozen N1, and the official fine-tuned Cellpose-SAM checkpoint on every identical validation case with exact shared failure rows and native frozen decoders. N5 passes only if mean AP exceeds the stronger comparator by more than 0.03744; both 10,000-resample paired group-bootstrap lower bounds are above zero; exact boundary F, d32 error, BSD distance, fine merges, and coarse splits are no worse than either comparator; and no condition loses more than 0.05 AP. Bootstrap seed is 2026123003.

Confirmation evaluates all three arms exactly once on every generation-5 image after an atomic spent transition and permanent access claim. It passes only if the lower 95 percent AP-delta bound exceeds 0.011828125 against Cellpose-SAM and zero against N1, mean AP exceeds both, all boundary, size, topology, and condition-preservation clauses hold, and every condition is retained. Bootstrap seed is 2026123004. Infrastructure failure after burn consumes the surface and is retained without a verdict.

If every clause passes, the permitted statement is limited to improvement on the controlled synthetic generation-5 protocol. Only then may the method be promoted by its scientific name in the registry, manuscripts, and companion product. Anything else is retained as a negative result and triggers a separately preregistered candidate without rewriting this protocol.
