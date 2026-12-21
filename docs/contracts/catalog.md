# FrothSeg contract catalog

This catalog governs the two persisted artifact boundaries owned by FrothSeg. Detailed scientific invariants remain in the named producer and consumer tests; the schemas here define the common JSON envelope and keep every committed document inside a versioned boundary. Non-JSON weights and exports are validated by their model tests and cryptographic run receipts.

## Contracts

| id | version | owner | schema file | example | documents | producer test | consumer test | missing-data behavior | provider | model io | swap test | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| derived-artifact | 1.0.0 | data-pipeline/fslab/pipeline.py | docs/contracts/schemas/derived-artifact.schema.json | - | data/derived/**/*.json | tests/test_pipeline_smoke.py | tests/test_release_evidence.py | missing: the requested case, benchmark, temporal record, or showcase view is unavailable and the consumer names the absent artifact without computing a substitute | fixture:data/derived | - | tests/test_check_artifacts.py | real |
| model-release | 1.0.0 | data-pipeline/fslab/model_registry.py | docs/contracts/schemas/model-release.schema.json | - | models/**/* | tests/test_learned_artifacts.py | tests/test_method_registry.py | missing: inference refuses the absent checkpoint or export and reports the model identifier; training remains an explicit offline operation | baseline:data-pipeline/fslab/model_registry.py | in: normalized image tensor and declared calibration; out: instance labels or dense fields under the recorded decoder | tests/test_release_evidence.py | real |

## Planned research slots

| slot | governing contract | external evidence | promotion boundary | status |
|---|---|---|---|---|
| LamellaRefine BS-3 | model-release 1.0.0 plus `docs/design/features/lamella-refine/design.md` | `$CAOS_TRAINING_ROOT/n3-lamella-refine` | the failed exact-boundary mechanism gate prohibits training, confirmation access, and a registry row | retained negative mechanism result |
| InstanceVector BS-4 | model-release 1.0.0 plus `research/frontier/instance_vector/PREREGISTRATION.md` | `$CAOS_TRAINING_ROOT/n4-instance-vector` | the failed exact-target mechanism gate prohibits training, confirmation access, and a registry row | retained negative mechanism result |
| AffinityGraph BS-5 | model-release 1.0.0 plus `research/frontier/affinity_graph/PREREGISTRATION.md` | `$CAOS_TRAINING_ROOT/n5-affinity-graph` | failed morphometry, condition, and topology preservation prohibits confirmation access and a registry row | retained negative development result |
| AffinityGuard BS-6 | derived-artifact 1.0.0 plus `research/frontier/affinity_guard/PREREGISTRATION.md` | compact feasibility evidence only | arithmetic infeasibility prohibits implementation, surface generation, and a registry row | retained negative design-feasibility result |
| MorphAffinity BS-7 | model-release 1.0.0 and derived-artifact 1.0.0 plus `docs/design/features/morph-affinity/design.md` | `$CAOS_TRAINING_ROOT/n7-morph-affinity` | the terminal calibration null prohibits development, confirmation, and a registry row; generations 7 and 8 remain sealed-unspent | retained negative calibration result |
| ParetoRouter BS-8 | model-release 1.0.0 and derived-artifact 1.0.0 plus `docs/design/features/pareto-router/design.md` | `$CAOS_TRAINING_ROOT/n8-pareto-router` | protected evaluation is prohibited unless the authenticated 320-case group-cross-fitted mechanism gate passes | reviewed, implementation ready, mechanism not executed |

## History

| contract | version | date | change | kind |
|---|---|---|---|---|
| derived-artifact | 1.0.0 | 2026-12-16 | First versioned boundary for committed offline results and showcase evidence. | initial |
| model-release | 1.0.0 | 2026-12-16 | First versioned boundary for model run records, checkpoints, exports, and parity evidence. | initial |
