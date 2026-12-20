# MorphAffinity fixed calibration, fresh-development, and confirmation protocol

Status: amended during pre-execution adversarial implementation review and frozen before any N7 calibration, fresh-surface creation, or protected evaluation.
Candidate: N7 MorphAffinity selective consensus ensemble.
Scope: controlled synthetic instance-segmentation evidence only; no plant-domain or universal claim.

Amendment before first execution: the earlier public geometry-seed bases 9,000,000 and 10,000,000 are superseded. Because the renderer and truth generator are public repository code, fixed public seeds made the nominally encrypted holdouts exactly reconstructible and therefore made custody illusory. No N7 surface or calibration existed when this defect was found. The cryptographic-entropy custody contract in section 3 is the frozen replacement, and this amended preregistration hash is part of the executed closure.

## 1. Rationale after N5 and N6

N5 learned affinities improved AP, boundary F, and N1 topology but distorted bubble-size evidence when used as a whole-image decoder. N6 proposed a case selector between N1 and N5, but a preregistered feasibility check proved that no selector over those two arms could equal Cellpose-SAM's zero coarse splits. N7 adds a mask-changing Cellpose-consensus repair and may select among native N1, raw N5, repaired N5, and native Cellpose-SAM. It is a selective consensus ensemble over frozen implementations, not an independent new backbone.

Because the N7 mechanism was chosen after inspecting the consumed N5 validation result, that validation surface is forbidden for N7 admission. N7 uses existing working calibration only for parameter selection, then one fresh candidate-owned development generation and one separately sealed confirmation generation.

## 2. Fixed consensus repair and selector

The repair maps every N5 instance to the Cellpose-SAM instance with greatest pixel overlap. A mapping is eligible only when intersection divided by N5 instance area is at least a calibrated containment threshold. All eligible N5 fragments mapped to the same Cellpose instance are merged by relabelling their existing pixels; the repair never adds foreground outside the frozen N5 component masks. Unassociated N5 instances remain unchanged. Empty masks have count zero, d32 zero, foreground IoU one only when both masks are empty, and IoU zero when exactly one is empty.

For each case, the selector computes four truth-free features for raw N5 and repaired N5 against native N1 and Cellpose-SAM: absolute count ratio, absolute predicted d32 ratio, foreground-mask IoU, and mean containment support among associated fragments. Feature computation or inference failure closes to native N1 with the shared failure row retained.

The deterministic grid is containment threshold `{0.50, 0.70, 0.90}`, count ratio `{0.05, 0.10, 0.20, 0.30}`, d32 ratio `{0.02, 0.05, 0.10, 0.20}`, support IoU `{0.80, 0.90, 0.95}`, and containment support `{0.50, 0.70, 0.90}`. For each case the ordered choices are repaired N5, raw N5, native N1, then native Cellpose-SAM. A learned-affinity arm is eligible only if it meets every selected feature threshold against at least one reference; otherwise the two native references are resolved by the smaller N1-versus-Cellpose d32 disagreement to the ensemble calibration median, with N1 winning an exact tie.

Calibration runs once on all 64 working calibration cases. A configuration is eligible only if it exceeds the stronger native comparator by more than 0.03 mean AP, exact boundary F is not worse, d32 error and BSD are not worse than both comparators, fine merges and coarse splits are no worse than both, and no condition loses more than 0.05 AP against either. Highest eligible mean AP wins, and lexicographic first wins ties. No eligible configuration is a calibration null and stops N7.

## 3. Bound identities and two sealed fresh surfaces

N7 binds N5 candidate identity SHA-256 `4220ff4e0ab02a5acfd781042c5dbdbb79f7a36f4bec2d3a326edebead6e7996`, every selected checkpoint hash, N5 decoder and inference-code hashes, and canonical N1 and Cellpose-SAM comparator bindings. Runtime verification recomputes every binding; agreeing metadata without matching files is refused.

Before calibration, two independent age-encrypted archives are created and sealed under `$CAOS_TRAINING_ROOT/n7-morph-affinity`. Each plan is generated only at seal time from the operating system cryptographic random-number generator. The plaintext plan, including all sample, group, geometry-seed, appearance-seed, and generator-spec records, exists only inside its encrypted archive. Public manifests retain only strong plan, generator, identity-set, overlap-proof, binding, code-closure, and ciphertext commitments; they never disclose reconstructible seeds or row/spec lists. The distinct archive decryption identities, not the entropy source, are externally owner-custodied.

- generation 7 is fresh development: 16 conditions, 8 high-entropy geometry groups per condition, 2 appearances per group, 128 groups and 256 images;
- generation 8 is fresh confirmation with the same dimensions and an independently sampled high-entropy plan.

Both surfaces require zero overlap in sample, group, geometry-seed, and appearance-seed identities with working data, generations 1 through 5, and each other. Generation 6 does not exist and its absence is recorded. Each encrypted archive contains its complete private plan and commitments to the other surface's high-entropy identity sets. After its permanent single-use access claim, the decrypted plan, array identities, prior-surface overlap, and cross-surface commitments are reverified against the public sealed commitments before scoring. Both archives, generator contracts, bindings, overlap proofs, complete executed code closure, and distinct age recipients are sealed before calibration. Prior archives remain candidate-owned and unavailable.

The fixed order is: seal generations 7 and 8; verify all identities; run one working-calibration grid; freeze the selector; atomically spend and open generation 7 once; run the development decision; atomically spend and open generation 8 once only if development passes.

## 4. Fresh development and confirmation admission

Fresh development evaluates N7, native N1, and official fine-tuned Cellpose-SAM on every generation-7 case with identical failure rows. N7 passes only if mean AP exceeds the stronger comparator by more than 0.03744; both 10,000-resample paired group-bootstrap lower bounds are above zero; exact boundary F, d32 error, BSD distance, fine merges, and coarse splits are no worse than either comparator; and no condition loses more than 0.05 AP. Bootstrap seed is 2027010703.

Confirmation evaluates the same frozen candidate and comparators exactly once on all generation-8 cases. It passes only if the lower 95 percent AP-delta bound exceeds 0.011828125 against Cellpose-SAM and zero against N1, mean AP exceeds both, all preservation and condition clauses hold, and every condition is retained. Bootstrap seed is 2027010704. Infrastructure failure after either burn consumes that surface and is retained without a verdict.

Only a full confirmation pass permits the limited statement that MorphAffinity improved the controlled synthetic generation-8 protocol. Any failure is retained and cannot be repaired by changing this frozen mechanism, grid, ordering, surfaces, or criteria.
