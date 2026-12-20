# LamellaRefine fixed development and confirmation protocol

Status: **pre-run**. Written on 2026-12-16 before an N3 model was trained or an N3 metric was emitted. A calibration-only design diagnostic was interrupted before it produced output and is not evidence for this protocol. The consumed synthetic test, BBBC038 surfaces, and every existing reserve slice remain forbidden.

## Question and candidate

Can a small residual field refiner, conditioned on the frozen published LamellaStar ensemble and the source image, correct pixel-level lamella placement enough to exceed the reproduced LamellaStar development result without sacrificing condition stability?

The candidate is named **LamellaRefine**. It is a sibling research method, not a redefinition of LamellaStar. Published N1 and the completed RadialLamella negative result remain byte-identical.

## Evidence available before the run

- The published three-member LamellaStar ensemble reproduces validation mean AP `0.524` on 64 images from 32 latent groups (`verification/p1-ensemble-spread.json`).
- The P-5 diagnostic reports boundary F `0.6169` at exact-pixel tolerance and `0.9577` at one pixel. It also shows that reducing fine-froth merges from `59.5` to `33.0` with the centroid-offset arm did not improve fine-froth AP (`0.41175` to `0.41075`). Marker replacement alone is therefore not the target of this proposal.
- The centroid-offset arm was a null at validation AP `0.47928125`; its calibration ignored learned divergence. RadialLamella was a null at validation AP `0.07490625`. Both results remain retained.
- `verification/r1-checkpoint-selection.json` shows that lowest pixelwise validation loss is not a proxy for instance AP. This protocol therefore fixes the training-loss checkpoint rule before the run and judges admission only on the frozen instance-level development evaluation.

The mechanism follows the coarse-to-fine refinement principle of PointRend (Kirillov et al., CVPR 2020, DOI `10.1109/CVPR42600.2020.00982`), model-agnostic boundary correction in SegFix (Yuan et al., ECCV 2020, arXiv `2007.04269`), and global/local refinement in CascadePSP (Cheng et al., CVPR 2020, DOI `10.1109/CVPR42600.2020.00891`). LamellaRefine is not claimed to reproduce those systems. It tests a froth-specific residual-field formulation on the repository's existing N1 outputs.

The adverse evidence is explicit. Gauen and Fridovich-Keil's Boundary Adaptation study (arXiv `2612.00311`, 2026-11-30) states that topology-preserving sparse boundary updates cannot introduce missing components or holes and that their ceiling depends on the coarse mask's topology. FrothSeg's dominant errors are merges and splits, so a boundary-only refiner is not presumed capable of fixing them. LamellaRefine is allowed to continue only if the truth-guided seam oracle below first demonstrates topology-changing AP headroom and improves both error directions. Two 2026 domain studies motivate broader context without validating this implementation: SCB-UNet3+ (DOI `10.1088/2631-8695/aeb6a4`) combines multi-scale context and boundary learning, while Yang et al. (DOI `10.37190/ppmp/226664`) combine highlight-overlap correction with multi-directional edge constraints. Their datasets, tasks, metrics, and code availability differ from this protocol, so their reported values are not comparable evidence for LamellaRefine.

The apparent conflict in the evidence is part of the hypothesis, not something hidden from it. N1's published boundary F is about `0.9876` at a two-pixel tolerance, but the same diagnostic falls to `0.6169` at exact-pixel tolerance. Boundary F is also a pixel-mass average: a missed seam between small touching bubbles changes few pixels while changing instance topology. A residual detail head can therefore be useful even when tolerant boundary F is saturated, because it is asked to correct the exact seam pixels that determine watershed ownership and high-IoU AP. Unlike the failed offset and radial candidates, it keeps the frozen N1 fields as a zero-residual baseline and changes both contour placement and the flooding surface, not markers alone.

The source boundary was refreshed on 2026-12-16. Peng et al. (PLOS ONE 2026, DOI `10.1371/journal.pone.0362662`) describe 300 froth images and boundary maps and link `github.com/LDG229/data`. The repository exposes GPU U-Net code, images, masks, a 65.6 MB checkpoint, and results, but its repository metadata declares no license. `RezaDadbin/copper-froth-segmentation` distributes MIT-licensed code but explicitly does not distribute its Sungun images. Neither source supplies reusable licensed image data, so neither is downloaded or used. They do not remove the product's current absence of a reusable, licensed, per-bubble real-froth confirmation set.

## Information boundary

Development uses the frozen learned-v2 generator contract, source-contract SHA-256 `5c41f1da13d98f1b02566e5aa607b2aadf573a62221d6b891fd1ead1ca8d9835`. Because the published mixed NPZ also contains the consumed test arrays, N3 never opens that NPZ. Before the oracle, it filters `learned_dataset_matrix()` by metadata to train, validation, and calibration, then materializes and seals a separate working-only archive under `$CAOS_TRAINING_ROOT/n3-lamella-refine`; its fixed 320-row contract SHA-256 is `5866f0b850d8b76c515bb4ea2919c8041d62bf62353d6580699902765fcff404`:

- `train`: fit refiner weights;
- `validation`: select the lowest fixed composite validation-loss checkpoint and perform the one development admission evaluation;
- `calibration`: choose decoder parameters from the fixed grid;
- `test`: forbidden.

The frozen base fields are logit means of the published N1 members with seeds `20260725`, `20260726`, and `20260727` under `models/lamellastar-v1/members`. No N1 parameter, BatchNorm statistic, or checkpoint is updated. Because those members were fit on the same train split, their train predictions are in-sample stacked features; this is declared as a likely failure mode and is why confirmation, if reached, uses new latent geometries.

All temporary tooling lives under `$CAOS_TEMP_ROOT/FrothSeg`. All cached fields, checkpoints, model outputs, and evidence live under `$CAOS_TRAINING_ROOT/n3-lamella-refine`. Nothing from training or confirmation is written into the checkout.

## Required no-GPU mechanism diagnostic

Before any N3 parameter is trained, the published N1 ensemble is run on CPU over calibration representatives only. This is an already-observed selection surface, not test or confirmation. The diagnostic keeps N1 foreground, distance, and center probabilities fixed, substitutes the exact symmetric seam target for the boundary field, and searches only the decoder grid already fixed below. It reports AP, exact-pixel boundary F, d32 relative error, BSD Wasserstein distance, fine-froth merges, and coarse-froth splits under the same failure accounting as the later evaluation.

The mechanism is falsified and N3 stops before GPU if any condition holds:

1. best seam-oracle calibration mean AP is not strictly greater than published-N1 calibration AP plus `0.03744`;
2. best seam-oracle exact-pixel boundary F is less than published-N1 exact-pixel boundary F plus `0.05`;
3. fine-froth mean merges are not strictly below published N1;
4. coarse-froth mean splits are not strictly below published N1.

The diagnostic is a ceiling check, not a result of the candidate. Passing it authorizes training but makes no performance claim. Its script, configuration, inputs, and report are preserved under `$CAOS_TRAINING_ROOT/n3-lamella-refine` before training begins.

## Frozen architecture

For each image, the frozen base supplies four N1 logits: foreground, dilated lamella boundary, normalized interior distance, and center evidence. LamellaRefine receives five input channels: grayscale image plus the sigmoid of those four logits.

The trainable refiner is:

1. `Conv2d(5, 24, 3, padding=1, bias=false)`, `BatchNorm2d(24)`, `SiLU`;
2. two residual blocks, each `Conv2d(24, 24, 3, padding=d, dilation=d, bias=false)`, `BatchNorm2d(24)`, `SiLU`, then `Conv2d(24, 24, 3, padding=1, bias=false)`, `BatchNorm2d(24)`, with dilations `1` and `2`;
3. `Conv2d(24, 5, 1)` with every weight and bias initialized to zero.

Outputs 0-3 are residual logits added to the frozen N1 logits, so the initial model reproduces the N1 fields exactly. Output 4 is an exact-seam logit. The exact-seam target marks both foreground pixels adjacent to a horizontal or vertical instance-id change, without the dilation used by the published N1 boundary target.

No attention, pretrained external backbone, test-time augmentation, stochastic depth, or architecture search is permitted.

## Frozen training protocol

- seeds: `20261216`, `20261217`, `20261218`;
- 80 epochs per seed, batch 8;
- AdamW, learning rate `3e-4`, weight decay `1e-4`;
- no augmentation and no learning-rate sweep;
- CUDA mandatory; CPU fallback forbidden;
- deterministic PyTorch algorithms and fixed epoch order `default_rng(seed + epoch)`;
- selected checkpoint: minimum composite validation loss, first epoch wins ties;
- ensemble: arithmetic mean of member logits after applying each member's residual; exact-seam logits use the same mean.

The composite loss is fixed as:

1. foreground BCE plus soft Dice;
2. dilated-boundary BCE weighted by `1 + 4 * truth`;
3. `2 * smooth_l1(sigmoid(distance_logit), distance_truth)`;
4. center BCE weighted by `1 + 6 * truth`;
5. `2 *` exact-seam loss, where exact-seam loss is BCE weighted by `1 + 8 * truth` plus soft Dice.

Each epoch atomically writes model, optimizer, history, full configuration, frozen-N1 weight hashes, and dataset hash. Resume is allowed only when all trajectory-affecting fields match.

## Fixed calibration and decode

The candidate decoder uses corrected foreground, distance, and center fields. Its flooding surface is `mixed_boundary - corrected_distance`, and its marker surface is `(1 - center_weight) * corrected_distance * (1 - mixed_boundary) + center_weight * corrected_center`. The boundary surface is `(1 - seam_weight) * corrected_dilated_boundary + seam_weight * exact_seam`.

One appearance realization per calibration latent group is scored over the complete Cartesian grid:

- foreground threshold: `0.5`, `0.6`;
- boundary threshold: `0.5`, `0.65`;
- marker threshold: `0.10`, `0.15`, `0.20`;
- minimum marker distance: `2`, `3`;
- center weight: `0.25`, `0.50`, `0.75`;
- seam weight: `0.50`, `0.75`, `1.00`.

The first lexicographic maximum mean AP wins ties. The grid is never changed after an N3 probability field is inspected.

## Recovery, compute budget, and kill rules

Before training, a CUDA smoke must exercise frozen-field loading, forward, every loss term, backward, optimizer, atomic checkpoint, resume, and decode on two train rows. Failure stops the run.

The first seed is trained and calibrated before the remaining two seeds. N3 is killed and recorded as a negative result without training seeds two and three if any of these occurs:

- non-finite loss or parameters;
- CUDA out-of-memory above the available 8 GB device envelope;
- checkpoint/resume mismatch;
- first-member calibration mean AP below `0.50` after 80 epochs;
- the calibrated decoder produces zero instances on any calibration group representative.

If the sentinel passes, the maximum training budget is three seeds times 80 epochs. Calibration is evaluated once per completed member and once for the fixed ensemble; no grid widening or seed replacement is allowed.

## Development admission

The reproduced comparators are the frozen published three-member N1 ensemble and the official fine-tuned Cellpose-SAM arm, evaluated with the candidate on the same 64 validation images. N1 uses its published calibration. Cellpose-SAM uses the immutable checkpoint and inference settings in `models/cellpose-sam-cpsam-v2/run.json`; an unavailable official engine blocks admission rather than authorizing a substitute. Candidate and comparator cases are paired by latent group after averaging the two appearance variants. All arms use the same truth, `full_instance_metrics`, group/condition aggregation, and retained failure rows. Candidate and N1 use their frozen watershed decoders; Cellpose-SAM uses its recorded official instance decoder. No arm may be postprocessed, selectively dropped, or assigned a different failure policy.

All clauses must pass against both reproduced comparators:

1. candidate validation mean AP is strictly greater than `max(N1 mean AP, Cellpose-SAM mean AP) + 0.03744`;
2. each two-sided 95 percent paired group-bootstrap interval for candidate-minus-comparator mean AP, 10,000 resamples with seed `2026121603`, has lower bound above zero;
3. no condition mean AP delta is below `-0.05`;
4. exact-pixel boundary F is no lower than the comparator;
5. mean d32 relative error and mean BSD Wasserstein distance are no higher than the comparator;
6. fine-froth mean merges and coarse-froth mean splits are both strictly below the comparator.

Anything else is a development null. A development null never opens confirmation data. It is retained, and the next proposed method must be separately preregistered.

## Fresh generation-3 confirmation, sealed before any GPU run

After this preregistration is frozen and before any CUDA smoke or N3 training, a builder materializes the encrypted archive `$CAOS_TRAINING_ROOT/n3-lamella-refine/confirmation-g3.npz.age` using the same 16 condition specifications and renderer version as the working matrix. The builder receives only a bound age public recipient; the NPZ plaintext exists in memory and is streamed to age encryption without a plaintext filesystem path. The private identity remains under separate external custody and is unavailable to training, calibration, development, and ordinary study processes. The builder may write and hash ciphertext and metadata, but neither a person nor a scoring/inference process may inspect images, labels, previews, distributions, or scores. The fixed design is:

- geometry seed base `5_000_000`;
- eight independent latent geometry groups per condition;
- two appearance variants per group;
- 256 images and 128 independent groups total;
- group id `syn3-{condition}-g{00..07}`;
- geometry seed `5_000_000 + condition_index * 10_000 + group_index * 100`;
- split `confirmation`, source id `frothseg-synthetic-v3-confirmation`;
- image size 192.

For each appearance index, `_group_samples` fixes `appearance_seed = geometry_seed + appearance_index + 1`. Before any N3 GPU operation, the builder writes `confirmation-g3.manifest.json`, proves zero overlap with the working matrix and reserve generations 1 and 2 on sample id, group id, geometry seed, and appearance seed, hashes generator parameters and archive bytes, and atomically registers `confirmation-g3.seal.json`. The seal records the fixed 128 groups, 256 samples, 16-condition counts, renderer/source identifiers, generation parameters, all overlap-set digests, and archive digest. A mismatch, overlap, or pre-existing unregistered archive stops the study. Generation-2 `l2` is N2-owned and remains unspent; it is never reused by N3.

The sealed archive remains inaccessible through development. If development admission fails, it stays sealed and unspent for this protocol but cannot be reassigned to another candidate. If development passes, the confirmation runner atomically changes the ledger from `sealed-unspent` to `spent` before opening the archive or reading any image/label array. A crash or infrastructure failure after that transition burns the surface: the run may be diagnosed but not repeated for a confirmation verdict. Before the atomic transition, the runner additionally hashes the frozen N1, Cellpose-SAM, and N3 weights/configurations; any mismatch stops without opening the archive.

No threshold, checkpoint, loss, or architecture is changed after generation. Candidate, published N1, and the official fine-tuned Cellpose-SAM arm are evaluated exactly once on every one of the same 256 images. N1 uses its published calibration. Cellpose-SAM uses the immutable checkpoint and inference settings recorded by `models/cellpose-sam-cpsam-v2/run.json`; it is neither retrained nor retuned. N3 uses only the calibration frozen before generation. All three arms use the same image bytes, truth labels, `full_instance_metrics`, group aggregation, and condition aggregation.

An inference or decode exception, non-finite output, empty malformed result, or missing case is retained through one shared failure-row constructor. For a row with `nGt` truth instances at the fixed 192 pixel image size, the constructor records `nPred=0`, `tp=0`, `fp=0`, `fn=nGt`, `merges=max(nGt, 1)`, `splits=max(nGt, 1)`, `AP=AP50=AP75=PQ=SQ=RQ=0`, exact-boundary precision/recall/F `=0`, `count_absolute_error=max(nGt, 1)`, `count_relative_error=1.0`, `d32_relative_error=1.0`, and `bsd_wasserstein=192*sqrt(2)=271.5290039756342` pixels. The row also records the failure class and message. These constants are frozen before any confirmation read, are identical for every arm, and keep the case in every global, group, condition, topology, boundary, and size denominator. No caller may synthesize a different penalty or drop a failed case. Infrastructure failure that prevents all three arms from receiving identical input stops the confirmation without a verdict. Official-engine unavailability is a blocker, not permission to substitute an imitation.

Archive access and ordering are fail closed. Burn holds an exclusive interprocess claim, rechecks the canonical comparator and candidate identities, validates the externally supplied age identity against the sealed public recipient, stores only a random one-use capability digest, and atomically commits `spent`. The guarded reader requires that in-memory capability and external identity, atomically creates a permanent access receipt before decryption, hashes and decrypts the same ciphertext bytes, and refuses every later open. A crash after burn or access claim permanently consumes the surface. Direct NumPy/zip reads through the confirmation runner are impossible because the sealed artifact is age-encrypted and are also forbidden and tested. CUDA initialization, tensor allocation, model loading, and inference hooks are forbidden until the seal exists; confirmation model loading is additionally forbidden until the burn commit succeeds. The seal and burn transitions each write and fsync a complete uniquely named sibling file before `os.replace`; a crash before replacement leaves the prior valid state, while a crash after replacement exposes only the complete next state. Canonical comparator `run.json`, declared weight/checkpoint, embedded decoder/calibration, and inference-setting hashes are bound in the seal and rechecked immediately before burn.

The paired statistic averages the two appearances within group. Confirmation uses condition-stratified 10,000-resample group bootstraps with seed `2026121604`: within each of the 16 conditions, eight groups are resampled with replacement, then all 128 resampled group deltas are averaged. Candidate-minus-N1 and candidate-minus-Cellpose-SAM are bootstrapped separately; passing both avoids selecting the easier comparator after the read.

Confirmation requires all clauses:

1. the lower bound of the two-sided 95 percent stratified-bootstrap interval for candidate-minus-Cellpose-SAM mean AP is strictly greater than `0.011828125`, the independently measured N1 ensemble-to-ensemble spread margin;
2. the lower bound of the two-sided 95 percent stratified-bootstrap interval for candidate-minus-N1 mean AP is strictly greater than zero;
3. candidate mean AP exceeds each comparator's mean AP;
4. against each comparator, no condition mean AP delta is below `-0.05`;
5. exact-pixel boundary F is no lower than either comparator;
6. candidate mean d32 relative error and mean BSD Wasserstein distance are no higher than either comparator;
7. candidate fine-froth mean merges and coarse-froth mean splits are both strictly below each comparator.

If any clause fails, the result is a confirmation null. If all pass, the permitted statement is limited to a controlled synthetic generation-3 improvement over the frozen N1 and Cellpose-SAM comparators. It is not a plant-domain, universal, or state-of-the-art claim. The published Cellpose-SAM test AP `0.509890625` remains context only; the confirmation claim uses only the new common generation-3 surface.
