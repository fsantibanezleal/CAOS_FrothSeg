# MorphAffinity fixed calibration, development, and confirmation protocol

Status: frozen before N7 calibration, implementation, generation-7 creation, or protected evaluation.
Candidate: N7 MorphAffinity.
Scope: controlled synthetic instance-segmentation evidence only; no plant-domain or universal claim.

## 1. Rationale after N5 and N6

N5 learned affinities improved AP, boundary F, and N1 topology but distorted bubble-size evidence when used as a whole-image decoder. N6 proposed a case selector between N1 and N5, but a preregistered feasibility check proved that no selector over those two fixed arms could satisfy the Cellpose-SAM coarse-split clause. N7 therefore changes the mask partition while preserving N1's foreground union exactly.

The hypothesis is narrow: N5 labels can identify where a merged N1 instance should be partitioned, while N1's foreground support protects contour area and morphometry. N7 is deterministic post-processing over the frozen N1 and N5 identities. It does not retrain either model or reinterpret N5's failed verdict.

## 2. Fixed constrained partition

For each native N1 instance, N7 intersects that mask with the frozen N5 label map. N5 fragments smaller than a calibrated fraction of the N1 instance are discarded as daughter proposals. If fewer than two or more than the calibrated maximum number of daughters remain, the original N1 instance is returned unchanged. Otherwise every pixel in the original N1 mask is assigned to the nearest retained daughter seed by exact Euclidean distance, with source label then row and column as deterministic tie breakers. The output partitions the original N1 mask: it cannot add or remove foreground pixels, merge two N1 instances, or create an unassigned pixel.

After partitioning the case, a truth-free guard compares the candidate with native N1. It returns the partition only when predicted instance count does not decrease, absolute count ratio is within the calibrated threshold, and absolute predicted d32 ratio is within the calibrated threshold. Otherwise it returns native N1 exactly.

The calibration grid is daughter fraction `{0.05, 0.10, 0.20, 0.30}`, maximum daughters `{2, 3, 4}`, count ratio `{0.05, 0.10, 0.20, 0.30}`, and d32 ratio `{0.02, 0.05, 0.10, 0.20}`. It is evaluated once on all 64 calibration cases. A configuration is eligible only if it exceeds N1 mean AP by more than 0.03, exact boundary F is not worse, d32 error and BSD are no worse than both N1 and Cellpose-SAM, fine merges and coarse splits are no worse than both, and no condition loses more than 0.05 AP against either comparator. The eligible configuration with highest mean AP wins; lexicographic first wins ties. No eligible configuration is a calibration null and stops the candidate.

## 3. Bound inputs and protected surfaces

N7 binds N5 identity SHA-256 `4220ff4e0ab02a5acfd781042c5dbdbb79f7a36f4bec2d3a326edebead6e7996`, its selected checkpoints, decoder, and the canonical N1 and Cellpose-SAM comparator bindings. It uses only the working calibration surface to choose the fixed partition and guard parameters.

Before calibration, a new age-encrypted generation-7 archive is created under `$CAOS_TRAINING_ROOT/n7-morph-affinity`. It contains 16 conditions, 8 independent geometry groups per condition, and 2 appearances per group: 128 groups and 256 images. Geometry seeds start at 9,000,000. Sample, group, geometry-seed, and appearance-seed overlap with working data and generations 1 through 5 must be zero; generation 6 does not exist and its absence is recorded. The archive, generator contract, N1/N5/Cellpose bindings, and overlap proofs are atomically sealed. Prior candidate archives remain unavailable.

The fixed order is: seal generation 7; verify all identities; run one calibration grid; if calibration passes, freeze the candidate; run one development comparison on every validation case; burn and open generation 7 exactly once only if development passes.

## 4. Development and confirmation admission

Development evaluates N7, native N1, and official fine-tuned Cellpose-SAM on identical validation cases with shared failure rows. N7 passes only if mean AP exceeds the stronger comparator by more than 0.03744; both 10,000-resample paired group-bootstrap lower bounds are above zero; exact boundary F, d32 error, BSD distance, fine merges, and coarse splits are no worse than either comparator; and no condition loses more than 0.05 AP. Bootstrap seed is 2027010703.

Confirmation evaluates the fixed candidate and both comparators exactly once on all generation-7 images after an atomic spent transition and permanent access claim. It passes only if the lower 95 percent AP-delta bound exceeds 0.011828125 against Cellpose-SAM and zero against N1, mean AP exceeds both, all preservation and condition clauses hold, and every condition is retained. Bootstrap seed is 2027010704. Infrastructure failure after burn consumes the surface and is retained without a verdict.

Only a full confirmation pass permits the limited statement that MorphAffinity improved the controlled synthetic generation-7 protocol. Any failure is retained and cannot be repaired by changing this frozen grid or its criteria.
