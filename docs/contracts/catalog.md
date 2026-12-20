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
| LamellaRefine BS-3 | model-release 1.0.0 plus `docs/design/features/lamella-refine/design.md` | `$CAOS_TRAINING_ROOT/n3-lamella-refine` | no promoted LamellaRefine model document or registry row may exist until every oracle, development, and fresh-confirmation clause in `research/frontier/lamella_refine/PREREGISTRATION.md` passes | preregistered, not admitted |

## History

| contract | version | date | change | kind |
|---|---|---|---|---|
| derived-artifact | 1.0.0 | 2026-12-16 | First versioned boundary for committed offline results and showcase evidence. | initial |
| model-release | 1.0.0 | 2026-12-16 | First versioned boundary for model run records, checkpoints, exports, and parity evidence. | initial |
