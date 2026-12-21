# FrothSeg

[![CI](https://img.shields.io/github/actions/workflow/status/fsantibanezleal/CAOS_FrothSeg/ci.yml?branch=develop&label=CI)](https://github.com/fsantibanezleal/CAOS_FrothSeg/actions)
[![License](https://img.shields.io/github/license/fsantibanezleal/CAOS_FrothSeg)](LICENSE)

FrothSeg is a complete scientific product for flotation-froth bubble instance segmentation, bubble-size analysis, and temporal evidence. The repository contains data generation and ingestion, leakage-safe splits, training, calibration, inference, evaluation, export, visualization, documentation, and a companion web workbench. It is not a browser demo.

- Repository: <https://github.com/fsantibanezleal/CAOS_FrothSeg>
- Companion-site target: <https://frothseg.fasl-work.com>
- Current release source: `VERSION`
- License: MIT for repository-owned code; upstream engines and checkpoints retain their own licenses.

The companion site replays selected artifacts computed offline and provides a separate, bounded upload lane for SlimSAM, Otsu with connected components, highlight-seeded watershed, and distance-transform watershed. The selected precomputed cases and temporal sequences expose every evaluated method. Upload interaction never impersonates an offline engine.

## Areas

| Area | Folder | Status | What it holds |
|---|---|---|---|
| Web | [frontend/](frontend/) | active | Bilingual workbench, precomputed cases, sequence replay, deep pages, and bounded local inference |
| API | [app/](app/) | dormant: static delivery needs no server | Read-only evidence API source retained behind its documented activation trigger |
| Core pipelines | [data-pipeline/](data-pipeline/) | active | Generation, ingestion, grouped splits, training, calibration, inference, evaluation, and export |
| Packages | [shared application shell](https://github.com/fsantibanezleal/CAOS_APP_SHELL/releases/tag/v0.26.7) | active | Consumed release package for the standard header, navigation, tabs, theme, language, and architecture modal |
| Notebooks | [notebooks/](notebooks/) | active | Mirrored English and Spanish curricula covering methods, contracts, pipelines, and research evidence |
| Data | [data/](data/) | active | Versioned manifests, compact derived evidence, temporal results, and source-admission documentation |
| Contracts | [docs/contracts/](docs/contracts/) | active | Artifact schemas, catalog ownership, version history, consumer behavior, and readiness boundaries |
| Documentation | [docs/](docs/) | active | Architecture, methods, metrics, data, experiments, temporal analysis, operations, and limitations |
| Tests and gates | [tests/](tests/) and [scripts/](scripts/) | active | Scientific tests, contract tests, browser checks, planted defects, release gates, and reproducible commands |
| Deploy | [deploy/](deploy/) | active | Single GitHub Pages target for the custom-domain static application |

## Implemented methods

Every implementation emits a disjoint integer instance map with background `0` and bubble identities `1..N`. Native probabilities, polygons, boxes, masks, or watershed basins are adapted without replacing the method's scientific decision.

- Otsu with connected components
- Gradient immersion watershed
- Marker-controlled watershed
- Distance-transform watershed
- H-minima watershed
- SLIC with region-adjacency merging
- Lamella-valley constrained watershed
- Boundary/distance U-Net with watershed
- Deep-marker watershed
- GC-FSegNet
- StarDist 2D
- Cellpose-SAM
- YOLO froth instance segmentation
- SAM 2.1 image/video propagation
- LamellaStar
- ConstraintDistill

RadialLamella is a separate preregistered research candidate. It is not included in the released ranking until its fixed training and confirmation protocol completes.

## Evidence and results

The primary controlled comparison contains 64 untouched synthetic test images. Their latent geometry groups are disjoint from training, validation, and calibration. All 16 methods have all 64 result cells, for 1,024 evaluated method-sample pairs. The companion still selector displays 12 non-empty canonical cases for every method, or 192 method-case pairs; the 13-case diagnostic benchmark also retains the excluded empty control. Its showcase inventory binds 1,320 hashed files and 1,321 total files.

| Method | Mean AP | AP50 | PQ |
|---|---:|---:|---:|
| ConstraintDistill, three-member constrained selector | 0.5963 | 0.8668 | 0.7889 |
| LamellaStar, three-seed logit-mean ensemble | 0.5186 | 0.8279 | 0.7359 |
| Cellpose-SAM | 0.5099 | 0.8238 | 0.7227 |
| Boundary/distance U-Net with watershed | 0.4153 | 0.6987 | 0.6559 |
| Deep-marker watershed | 0.3247 | 0.5990 | 0.5694 |
| GC-FSegNet | 0.3190 | 0.5958 | 0.5582 |

ConstraintDistill is the confirmed offline composite selector and leads this controlled matrix. Its independent generation-12 confirmation passed the registered boundary, morphometry, topology, condition, and paired-bound clauses before integration. The earlier 0.0087 AP margin between LamellaStar and Cellpose-SAM remains smaller than the measured 0.0118 ensemble-to-ensemble spread and does not support a reliable difference between those two methods. Every value above is a controlled synthetic result, not plant accuracy or a field-superiority claim.

An adjacent-domain check on 64 BBBC038 images further limits interpretation: LamellaStar falls to 0.125 AP while Cellpose-SAM reaches 0.709. This surface contains cell nuclei, not froth, so it measures transfer failure and cannot establish flotation accuracy. The complete evidence is in `data/derived/method-benchmark.json`, `data/derived/release-report.json`, and `docs/benchmark/02_real-domain-transfer.md`.

## Temporal evidence

Five eight-frame sequences carry exact persistent identities. The temporal contract contains 16 methods by 5 sequences, or 80 method-sequence pairs and 640 prediction frames, represented by 840 temporal artifacts. Fifteen methods, including ConstraintDistill, run framewise and receive identities through declared IoU association. SAM 2.1 alone receives an exact first-frame cohort and propagates it with native video memory. Those protocols answer different questions and are never merged into one ranking.

Sequences are deterministic frame directories, not encoded video containers. This keeps exact truth, per-frame hashes, and interruption recovery explicit. The web workbench replays them as an interactive sequence with source, truth, prediction, overlay, tracking, and event views.

## Data and compute pipeline

The learned-data manifest defines 384 synthetic samples across 16 condition families: 192 training, 64 validation, 64 calibration, and 64 untouched test samples. Each latent geometry group has two independently rendered appearances, and both remain in the same split.

The executable flow is:

1. Generate exact labelled froth scenes or ingest a provenance-complete owned source.
2. Validate license, dimensions, grouping key, optional physical scale, and annotations.
3. Materialize a checksum-pinned cache outside the repository.
4. Train or fine-tune the selected implementation with recoverable checkpoints.
5. Select weights on validation and post-processing thresholds on calibration.
6. Read the untouched test once for the controlled comparison.
7. Run canonical diagnostics, transfer checks, and temporal evaluation separately.
8. Export model records, masks, descriptors, metrics, hashes, and release evidence.
9. Publish only compact validated artifacts to the companion website.

## Reproduce

All temporary, training, model-output, and cache roots must be supplied outside the source checkout according to the device operating instructions.

```powershell
./scripts/setup.ps1
./.venv-gpu/Scripts/python.exe scripts/check_cuda.py
./.venv-gpu/Scripts/python.exe scripts/build_learned_manifest.py
./.venv-gpu/Scripts/python.exe scripts/build_learned_cache.py

./.venv-gpu/Scripts/python.exe -m fslab.learning.train_unet --help
./.venv-gpu/Scripts/python.exe -m fslab.learning.train_multitask --help
./.venv-gpu/Scripts/python.exe scripts/train_yolo_seg.py --help

./.venv-gpu/Scripts/python.exe scripts/build_method_benchmark.py
./.venv-gpu/Scripts/python.exe scripts/build_release_report.py

./.venv-gpu/Scripts/python.exe -m pytest
./.venv-gpu/Scripts/python.exe -m ruff check .
python -B scripts/check_artifacts.py
python -B scripts/check_sdd.py

Set-Location frontend
npm test
npm run build
```

See [docs/README.md](docs/README.md) for the complete architecture, method theory, metrics, operational guides, and evidence interpretation.

## Evidence boundaries

- No licensed, redistribution-safe set of authentic flotation-froth images with per-bubble instance masks is admitted to the scored lane. Plant accuracy remains unmeasured.
- BBBC038 is adjacent-domain evidence only. Its objects and imaging physics do not represent froth.
- Cellpose-SAM and SAM 2.1 depend on checksum-recorded upstream assets that are not duplicated in Git.
- Native Windows TensorFlow does not provide the required StarDist CUDA path; WSL2 or Linux is the supported GPU route.
- Froth-state readouts are literature-grounded proxies, not calibrated plant-control setpoints.
- Physical units are emitted only when a traceable scale is supplied; otherwise morphometry stays in pixels.

## License

Repository-owned code is licensed under [MIT](LICENSE). Consult [ATTRIBUTION.md](ATTRIBUTION.md) and each model record before redistributing an upstream engine or checkpoint.
