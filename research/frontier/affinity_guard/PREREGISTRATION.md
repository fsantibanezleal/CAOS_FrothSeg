# AffinityGuard fixed calibration, development, and confirmation protocol

Status: frozen before N6 calibration, generation-6 creation, or protected evaluation.
Candidate: N6 AffinityGuard.
Scope: controlled synthetic instance-segmentation evidence only; no plant-domain or universal claim.

## 1. Rationale after the N5 development null

N5 AffinityGraph proved that learned local affinities improve validation AP, boundary placement, and N1 merge/split topology. It exceeded N1 by 0.0521 AP with a paired lower bound of 0.0427, but applying the graph decoder to every case damaged d32, size-distribution distance, condition stability, and coarse splits against Cellpose-SAM. N6 retains the trained N5 ensemble and its frozen decoder; it adds a truth-free case gate that falls back to native N1 whenever the two predictions disagree in morphometry or support.

The hypothesis is narrow: N5's useful corrections can be admitted only on cases where its predicted count, d32, and foreground support remain close to the stable N1 reference. This is a deterministic inference policy over two already frozen predictions, not a retraining of N5 and not a reinterpretation of its failed development verdict.

## 2. Inputs and fixed gate

The candidate binds the exact N5 identity SHA-256 `4220ff4e0ab02a5acfd781042c5dbdbb79f7a36f4bec2d3a326edebead6e7996` and the canonical N1 comparator binding. For each case it computes native N1 and N5 predictions and three truth-free disagreement features:

1. absolute count ratio `abs(n5_count - n1_count) / max(n1_count, 1)`;
2. absolute predicted d32 ratio `abs(n5_d32 - n1_d32) / max(n1_d32, 1e-6)`;
3. foreground-mask IoU between the two instance unions.

N5 is selected only when its count is not lower than N1, count ratio is at most the calibrated count threshold, d32 ratio is at most the calibrated d32 threshold, and foreground IoU is at least the calibrated support threshold. Otherwise the result is exactly native N1.

The calibration grid is count ratio `{0.05, 0.10, 0.20, 0.30}`, d32 ratio `{0.02, 0.05, 0.10, 0.20}`, and support IoU `{0.80, 0.90, 0.95}`. It is evaluated once on all 64 calibration cases. A configuration is eligible only if it exceeds N1 mean AP by more than 0.03, exact boundary F is not worse, d32 error and BSD are not worse, fine merges and coarse splits are not worse, and no condition loses more than 0.05 AP. The eligible configuration with highest mean AP wins; lexicographic first wins ties. If no configuration is eligible, N6 is a calibration null and stops.

## 3. Protected surfaces and ordering

Before calibration, a new age-encrypted generation-6 archive is created under `$CAOS_TRAINING_ROOT/n6-affinity-guard`. It contains 16 conditions, 8 independent geometry groups per condition, and 2 appearances per group: 128 groups and 256 images. Geometry seeds start at 8,000,000. Sample, group, geometry-seed, and appearance-seed overlap with working data and generations 1 through 5 must be zero. The archive, generator contract, N1 binding, N5 candidate binding, and overlap proofs are atomically sealed. Generations 3, 4, and 5 remain owned by their candidates and cannot be reused.

The fixed order is: seal generation 6; verify N1 and N5 identities; run the one calibration grid; if calibration passes, freeze the gate; run one development comparison on all 64 validation cases; burn and open generation 6 exactly once only if development passes.

## 4. Development and confirmation admission

Development evaluates N6, native N1, and official fine-tuned Cellpose-SAM on identical validation cases with shared failure rows. N6 passes only if mean AP exceeds the stronger comparator by more than 0.03744; both 10,000-resample paired group-bootstrap lower bounds are above zero; exact boundary F, d32 error, BSD distance, fine merges, and coarse splits are no worse than either comparator; and no condition loses more than 0.05 AP. Bootstrap seed is 2027010603.

Confirmation evaluates the same frozen gate and three arms once on every generation-6 image after an atomic spent transition and permanent access claim. It passes only if the lower 95 percent AP-delta bound exceeds 0.011828125 against Cellpose-SAM and zero against N1, mean AP exceeds both, all preservation and condition clauses hold, and every condition is retained. Bootstrap seed is 2027010604. Infrastructure failure after burn consumes the surface and is retained without a verdict.

If every clause passes, the permitted claim is limited to controlled synthetic generation-6 evidence. Only then may AffinityGuard be promoted by its scientific name. Failure at calibration, development, or confirmation is retained without weakening any observed criterion.
