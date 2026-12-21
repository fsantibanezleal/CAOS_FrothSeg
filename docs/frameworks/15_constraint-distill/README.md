# ConstraintDistill

ConstraintDistill is FrothSeg's confirmed composite selector for the controlled synthetic
contract. It is a complete offline method, not a browser approximation. The engine runs three
frozen segmentation arms: LamellaStar, Cellpose-SAM, and the AffinityGraph-derived MorphAffinity
repair. It then applies three small classifiers to truth-free image, morphology, boundary-support,
and arm-agreement features.

## Inference contract

1. LamellaStar produces a four-field logit-mean ensemble and its native watershed instances.
2. AffinityGraph consumes the image and LamellaStar fields; three members produce foreground and
   right/down same-instance affinities.
3. MorphAffinity merges AffinityGraph fragments only when Cellpose-SAM containment is at least
   0.9. It never changes AffinityGraph foreground support.
4. Three ConstraintDistill members evaluate the fixed 50-value feature schema. Unanimous fine-risk
   selects Cellpose-SAM; otherwise unanimous categorical choice selects one arm. Disagreement
   closes to LamellaStar.

The repository release assets live in `models/constraint-distill-v1`. The release manifest binds
all six promoted checkpoints and names LamellaStar and Cellpose-SAM as transitive dependencies.
`python scripts/promote_constraint_distill_assets.py` reproduces the promotion from verified
training assets under `$CAOS_TRAINING_ROOT`; ordinary inference never reads that training path.

## Evidence

The final one-use confirmation produced mean AP 0.604515625, compared with 0.5291171875 for
LamellaStar and 0.51358984375 for Cellpose-SAM. Paired lower bounds and every registered boundary,
size-distribution, morphometry, topology, and condition clause passed. The confirmation is recorded
in `research/frontier/constraint_distill/CONFIRMATION_RESULT.json`.

After confirmation, the product benchmark evaluated the frozen release on the shared 64-case test
matrix. `models/constraint-distill-v1/run.json` and
`data/derived/learned/constraint-distill-v1/benchmark.json` retain test and canonical metrics,
per-case selections, timings, environment, and model closure. The product test result is controlled
synthetic evidence and is not an additional tuning surface.

## Scope

ConstraintDistill is precomputed offline for every selected still case and sequence. It is absent
from live upload because its complete dependency graph includes several GPU models and official
Cellpose-SAM inference. The website replays canonical outputs; it does not impersonate the method
with a lightweight surrogate.

No authentic flotation-froth accuracy or process-control claim follows. That release gate still
requires licensed representative froth imagery, immutable per-bubble review masks, latent grouping,
scale calibration, and independent acceptance.
