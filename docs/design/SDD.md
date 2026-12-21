# Software design document: FrothSeg

FrothSeg is a scientific product for instance segmentation of flotation-froth imagery, bubble-size distribution measurement, and temporal froth evidence. The repository owns the complete offline lifecycle. The website is a companion workbench that replays selected evidence and exposes only the lightweight methods whose browser behavior is separately tested.

## Problem and non-goals

Flotation operators use the visible froth surface as a process signal, but a camera frame is not yet a population of bubbles. Touching caps, dark lamellae, specular highlights, motion, scale changes, loading, and defocus make bubble boundaries ambiguous. A useful system must produce instance masks, physical or pixel-scale size descriptors, temporal identities, uncertainty, and provenance without confusing a synthetic benchmark with plant accuracy.

The product answers four questions: which bubble instances are present, how their size distribution changes, whether identities and events persist through a sequence, and which method produced each number under which protocol. It supports data ingestion, generation, leakage-safe splitting, training, calibration, batch inference, evaluation, model export, artifact publication, replay, local-image inference, and audit.

Non-goals are explicit:

- The product does not infer flotation recovery, grade, reagent dosage, or control actions from a mask alone.
- Synthetic exact truth is controlled segmentation evidence, not a substitute for a licensed held-out plant dataset.
- The CC0 microscopy lane tests transfer to real dense touching objects; it is adjacent-domain evidence and never becomes a froth claim.
- The website does not train models and does not impersonate heavy Python or CUDA engines in JavaScript.
- Pixel diameters are not millimetres until a source supplies a valid scale calibration.
- A sequence is a registered frame stack unless the source registry explicitly records a video container and decoder.

## Executive brief

The first view of the Introduction frames the operational measurement problem for metallurgists, process engineers, laboratory teams, operations leaders, and computer-vision teams. It separates the initiative, the costs of inconsistent visual interpretation, the current operating context, the roles and decisions, the evidence trends, and the proposed measurement discipline. It is bilingual and source-bound.

Data file: content/executive.json

## Research basis

The design is based on the persisted FrothSeg research dossier and the implementations already measured in this repository. The sources below determine the method ladder and the interpretation limits.

| decision | research finding | primary source |
|---|---|---|
| Use thresholding as the lowest segmentation floor | Otsu selects a threshold by minimizing within-class variance | Otsu 1979, https://doi.org/10.1109/TSMC.1979.4310076 |
| Include immersion and marker-controlled watershed families | Watershed transforms expose touching-object separation and the sensitivity to markers and flooding surfaces | Vincent and Soille 1991, https://doi.org/10.1109/34.87344; Meyer 1994, https://doi.org/10.1016/0165-1684(94)90060-4 |
| Include flotation-specific marker construction | Highlight and intensity structure have been used to delineate froth bubbles | Sadr-Kazemi and Cilliers 1997, https://doi.org/10.1016/S0892-6875(97)00094-0 |
| Include superpixel segmentation | SLIC offers a region primitive with explicit compactness and scale controls | Achanta et al. 2012, https://doi.org/10.1109/TPAMI.2012.120 |
| Reproduce convolutional boundary and distance prediction | U-Net supplies dense learned features and watershed converts fields to instances | Ronneberger et al. 2015, https://doi.org/10.1007/978-3-319-24574-4_28 |
| Reproduce star-convex instances | StarDist predicts radial distances and suppresses overlapping polygons | Schmidt et al. 2018, https://doi.org/10.1007/978-3-030-00934-2_30 |
| Replicate current foundation segmentation | Cellpose-SAM supplies a generalist cell instance model and SAM 2.1 supplies prompted image and video propagation | Pachitariu et al. 2025, https://doi.org/10.1101/2025.04.28.651001; Ravi et al. 2024, https://arxiv.org/abs/2408.00714 |
| Replicate current froth-specific learned work | GC-FSegNet and recent YOLO segmentation provide contemporary domain comparisons | https://doi.org/10.3390/min15121301; https://doi.org/10.1016/j.flowmeasinst.2026.103507 |
| Propose LamellaStar | A boundary, distance, centre, and foreground model with gated skips targets the seam and basin structure of touching caps without iterative flow integration | repository studies in verification/n1-preregistered-ablation.json and verification/p1-ensemble-spread.json |
| Reject unsupported superiority | The LamellaStar ensemble has synthetic test AP 0.5186 versus 0.5099 for Cellpose-SAM, while the measured disjoint-ensemble spread is 0.0118, larger than the 0.0087 margin | verification/p1-ensemble-spread.json |
| Test domain dependence directly | On a fresh adjacent-domain split LamellaStar reaches AP 0.0446 while its synthetic reserve replicates within 0.0041; the synthetic ranking does not transfer | verification/p2-domain-randomization.json |
| Retain RadialLamella as a negative result | Replacing N1's instance decoder with learned radial polygons reduced development AP to 0.0749 versus reproduced N1 at 0.5240; the method never opened a reserve or test surface | research/frontier/radial_lamella/DEVELOPMENT_RESULT.json |
| Retain LamellaRefine as a pre-GPU mechanism null | Its truth-guided seam substitution improved AP and topology, but exact-boundary F decreased by 0.0027625 instead of improving by the required 0.05; generation 3 remains sealed and unopened | research/frontier/lamella_refine/MECHANISM_RESULT.json |
| Retain InstanceVector as a pre-GPU mechanism null | Exact centroid displacement, signed distance, and centre targets failed all six registered representation and decoder clauses | research/frontier/instance_vector/MECHANISM_RESULT.json |
| Retain AffinityGraph as a development null | Local-affinity learning improved AP and boundary evidence after three 100-epoch GPU runs, but failed d32, size-distribution, condition-floor, and Cellpose-SAM coarse-split preservation | research/frontier/affinity_graph/DEVELOPMENT_RESULT.json |
| Stop AffinityGuard before implementation | No selector over N1 and AffinityGraph can match Cellpose-SAM's zero coarse splits on the registered coarse cases; the best possible selector mean is 0.5 | research/frontier/affinity_guard/FEASIBILITY_RESULT.json |
| Retain MorphAffinity as a calibration null | The best selective consensus configuration improved calibration AP to 0.5943 but failed d32, bubble-size-distribution, fine-merge, and N1 condition-floor preservation; generations 7 and 8 remain sealed-unspent | research/frontier/morph_affinity/CALIBRATION_RESULT.json |
| Retain ParetoRouter as a working-mechanism null | Group-cross-fitted routing improved working AP to 0.6701 and passed boundary, BSD, and condition clauses, but failed d32, fine-merge, and coarse-split preservation; no protected surface was created | research/frontier/pareto_router/MECHANISM_RESULT.json |
| Promote confirmed constraint-oracle distillation | Generation 12 confirmed AP 0.6045 versus N1 at 0.5291 and Cellpose-SAM at 0.5136; both paired lower bounds and every boundary, size, topology, and condition clause passed | research/frontier/constraint_distill/CONFIRMATION_RESULT.json |
| Test multi-scale context and seam evidence together | Recent froth work combines scale/context/boundary learning or highlight correction with multi-directional edge constraints, but its private or non-comparable data cannot establish this candidate's result | https://doi.org/10.1088/2631-8695/aeb6a4; https://doi.org/10.37190/ppmp/226664 |

The real-froth release condition remains open, but not because reusable imagery is absent. A 2026-12-20 primary-source refresh found 2,250 CC BY 4.0 Magotteaux laboratory-flotation images and three Roboflow projects declaring CC BY 4.0 instance data. Magotteaux lacks per-bubble masks and traceable physical calibration. The versioned 300-image Roboflow candidate requires a credential and lacks verified acquisition provenance, leakage-safe grouping, physical scale, and independent annotation review; the 27-image and 200-image projects expose no immutable versions. Earlier unlicensed, unavailable, and paywalled sources remain rejected. `manifests/source-registry.json` records each exact blocker. No source clears the held-out contract until licensed immutable export, provenance, grouping, positive `mm_per_px`, and accepted annotations all pass.

UNVERIFIED: none. Claims about unavailable public froth annotations are bounded to the repositories and candidates recorded by the dated searches; they do not claim that such data cannot exist privately.

## Sizing and contracts

The complete canonical still matrix contains 16 methods by 64 held-out cases, or 1,024 method-case evaluations. The temporal matrix contains 16 methods by 5 sequences by 8 frames, or 640 prediction frames and 80 method-sequence pairs. Fifteen methods use framewise inference with common identity association; L7 alone uses native prompted propagation. The presentation surface selects 12 non-empty still cases and 5 sequences while retaining the full 13-case diagnostic benchmark, including the excluded empty control, offline. The showcase manifest binds 192 displayed method-case pairs, 1,320 hashed files, 1,321 total files, and 840 temporal artifacts.

The repository defines these boundaries:

| contract | producer | consumer | missing-data behavior | gate |
|---|---|---|---|---|
| source registry | manifests/source-registry.json and ingestion tools | split builder, release report, documentation | an unlicensed or unclassified source is refused | tests/test_data_sources.py |
| dataset split | data/derived/dataset-manifest.json | trainers and evaluation | a latent group in more than one split is refused | tests/test_dataset_splits.py |
| method registry | fslab.model_registry | benchmark, temporal bake, web manifest | an accepted method without executable evidence is refused | tests/test_model_registry.py |
| still benchmark | data/derived/method-benchmark.json | release report and web workbench | an absent method-case cell fails completeness | scripts/check_artifacts.py |
| temporal benchmark | data/derived/temporal-benchmark.json and showcase temporal manifest | sequence workbench | incomplete frames, identities, metrics, or hashes are refused | tests/test_temporal_bake.py |
| model bundle | models/*/run.json, checkpoint, parity record | batch inference and export | learned inference refuses an absent or mismatched checkpoint | tests/test_learned_registry.py |
| frontier research candidates | external custody, run, checkpoint, calibration, and result records under `$CAOS_TRAINING_ROOT` plus compact immutable results in `research/frontier/` | research evaluators; model registry only after full confirmation admission | absent custody evidence, mismatched code/model/comparator binding, failed admission, or consumed-surface reuse keeps a candidate research-only and refuses registry promotion | research/frontier/*/PREREGISTRATION.md and compact result documents |
| showcase artifact | labels.rle, preview, provenance and manifest row | browser replay | decoding or digest mismatch produces an explicit unavailable state | frontend tests and scripts/check_artifacts.py |
| release report | data/derived/release-report.json | deploy workflow and documentation | release remains incomplete when licensed calibrated real froth evidence is absent | scripts/check_product_completeness.py |

The contract catalog and schemas under docs/contracts/ make these boundaries machine-readable. Python producers and frontend consumers are checked against the same version lock. Generated artifacts are never rebuilt by CI or by the browser.

## Visualization catalog

| id | question | data contract | kind | interactions | linked views | placement |
|---|---|---|---|---|---|---|
| V1 | What does the selected froth field contain? | source frame, instance labels, method and case provenance | system view: the whole froth surface and its segmented bubble population | choose case and method, pan, zoom, vary overlay and mask style, inspect an instance | V2 boundary evidence, V3 size distribution, V4 sequence dynamics, V6 method comparison | App segmentation view and story context step |
| V2 | Where does the selected method split, merge, miss, or invent bubbles? | prediction and exact synthetic truth with matched, missed, and spurious instances | component view: an individual cap, seam, and neighboring boundary relation | select an instance and IoU threshold, toggle prediction and truth, inspect boundary distance | V1 population, V3 morphometry, V5 method mechanism | App quality view and story separation step |
| V3 | How is the bubble population distributed by size and shape? | per-instance equivalent diameter, area, eccentricity, solidity, d10, d50, d90 and d32 | domain diagram: bubble-size distribution and morphometry | brush bins, inspect quantiles, switch count and area weighting | V1 selected instances, V2 errors, V6 method comparison | App distribution and morphometry views |
| V4 | Which identities persist and where do births, deaths, merges, and splits occur? | temporal frames, identity assignments, event records, IDF1 and HOTA | dynamics view: registered frame stack, tracks, events, and time | play, pause, step, scrub, change speed, select method and view source, truth, prediction, or overlay | V1 current population, V2 current errors, V6 temporal ranking | App sequence lane and story dynamics step |
| V5 | How does a method turn image structure into instances? | method parameters, intermediate fields, checkpoint provenance, decoder settings | method-at-work view: threshold, markers, distance, boundary, radial, prompt, or learned fields | choose a method, inspect stages and thresholds, open its evidence and provenance | V1 output, V2 error mechanism, V6 benchmark point | Methodology, App provenance and story separation step |
| V6 | Which method is justified for this case, evidence requirement, and compute budget? | common-protocol metrics, timing, memory, licensing and lane eligibility | decision comparison: accuracy-cost scatter, robustness, ranking and declared limitations | filter methods, inspect Pareto points, switch metric and evidence domain | V1 selected artifact, V3 descriptors, V4 temporal evidence, V5 method details | Benchmark and story decision step |

## Technology and versions

| component | package | version | use | alternative considered |
|---|---|---|---|---|
| numerical arrays | numpy | 2.4.6 | image arrays, fields, metrics and artifact encoding | hand-written arrays rejected for correctness and interoperability |
| numerical transforms | scipy | 1.18.0 | distance transforms, filters, assignment and distributions | local approximations rejected because metric and watershed behavior must be reproducible |
| image analysis | scikit-image | 0.26.0 | morphology, watershed, SLIC, region graphs and measurements | an OpenCV-only stack rejected because the implemented methods use these reference primitives |
| image preprocessing | opencv-python-headless | 5.0.0.93 | deglare, flattening, blur and optical flow without desktop GUI dependencies | full OpenCV rejected because the pipeline is non-interactive |
| image encoding | pillow | 11.0.0 | deterministic PNG decode and encode | browser encoders rejected for offline artifact generation |
| mask encoding | pycocotools | 2.0.11 | COCO RLE encode, decode and round-trip validation | custom RLE rejected because interoperability matters |
| training runtime | torch | 2.13.0+cu126 | recoverable GPU training and learned inference | CPU-only training rejected by measured campaign time |
| vision training runtime | torchvision | 0.28.0+cu126 | tensor and vision operators paired with the CUDA runtime | unpaired versions rejected because binary compatibility is required |
| interchange authoring | onnx | 1.20.1 | portable model export | custom serialization rejected because parity support would be weaker |
| interchange runtime | onnxruntime | 1.23.2 | exported-model parity and bounded inference | framework-only deployment rejected because exports must be independently checked |
| automatic masks | cellpose | 4.2.1.1 | Cellpose-SAM fine-tuning and inference | an imitation implementation rejected in favor of the official engine |
| star-convex instances | stardist | 0.9.2 | official StarDist 2D training and polygon inference | a local polygon surrogate rejected in favor of the official engine |
| detection and masks | ultralytics | 8.4.106 | official YOLO segmentation training and inference | a hand-written detector rejected because it would not represent the named method |
| prompted propagation | sam-2 | 2b90b9f5ceec907a1c18123530e92e794ad901a4 | official image and video propagation at an immutable upstream commit | a framewise substitute rejected because it would change the task |
| model acquisition | huggingface-hub | 1.7.1 | immutable upstream asset retrieval and cache lineage | ad hoc downloads rejected because hashes and identifiers must be recorded |
| Windows StarDist runtime | tensorflow-cpu | 2.21.0 | supported StarDist graph execution on Windows | unsupported native Windows CUDA claims rejected |
| Linux StarDist runtime | tensorflow | 2.21.0 | supported CUDA-capable StarDist graph execution on Linux or WSL2 | a divergent model implementation rejected |
| training telemetry | tensorboard | 2.21.0 | training event records | unstructured console-only history rejected |
| pipeline tests | pytest | 9.1.1 | scientific, contract and guard tests | hand-run verification rejected |
| Python lint | ruff | 0.15.18 | deterministic source lint | editor-only lint rejected because CI must enforce it |
| optional API | fastapi | 0.140.0 | dormant read-only evidence API when its activation trigger is met | an active server rejected for the current static product |
| optional API server | uvicorn | 0.51.0 | bounded local serving of the dormant API | a production service rejected because the API is inactive |
| optional API client | httpx | 0.28.1 | API contract tests | browser-only probing rejected because tests need programmatic assertions |
| notebook kernel | ipykernel | 7.4.0 | executable English and Spanish curricula | environment-dependent implicit kernels rejected |
| notebook execution | nbclient | 0.11.0 | deterministic cell execution | UI-only execution rejected because the gate must be automatable |
| notebook format | nbformat | 5.11.1 | notebook validation and mirrored metadata | raw JSON manipulation rejected because notebook semantics matter |
| web shell | @fasl-work/caos-app-shell | 0.26.7 | routes, language, theme, tabs, documentation primitives and architecture modal | a hand-rolled shell is forbidden |
| browser model runtime | @huggingface/transformers | 4.2.0 | bounded SlimSAM inference on an uploaded image | online server inference rejected for privacy and deployment simplicity |
| web framework | react | 19.2.7 | component rendering | static HTML rejected because the workbench is interactive |
| web renderer | react-dom | 19.2.7 | DOM rendering and hydration-free static application startup | a second rendering framework rejected to keep one component model |
| web routing | react-router-dom | 7.18.1 | deep documentation, story and workbench routes | hash routing rejected because the custom domain supports materialized routes |
| equation rendering | katex | 0.16.47 | scientific equations in deep content | raster equations rejected for accessibility and theme support |
| interface icons | lucide-react | 0.469.0 | consistent accessible controls | bespoke icon drawings rejected because the shell already uses this vocabulary |
| interactive plots | uplot | 1.6.32 | efficient chart rendering for dense comparison views | static tables alone rejected because visual inspection is required |
| TypeScript compiler | typescript | 5.9.3 | strict type checking | unchecked JavaScript rejected at artifact and UI boundaries |
| TypeScript runner | tsx | 4.23.0 | typed build and gate utilities | duplicated JavaScript utilities rejected |
| web build | vite | 6.4.3 | deterministic static bundle and development server | a server-rendered stack rejected because no runtime backend is required |
| React build adapter | @vitejs/plugin-react | 4.7.0 | React transform integration | custom compiler wiring rejected |
| web tests | vitest | 4.1.10 | unit and component contract tests | browser-only manual checks rejected |
| browser gates | playwright | 1.62.0 | rendered route, interaction and screenshot verification | DOM-only tests rejected because layout and assets must be observed |
| Node types | @types/node | 22.20.0 | typed build scripts | untyped platform APIs rejected |
| React types | @types/react | 19.2.17 | component and hook contracts | implicit component shapes rejected |
| React DOM types | @types/react-dom | 19.2.3 | renderer contracts | untyped renderer calls rejected |
| contract code generation | openapi-typescript | 7.13.0 | OpenAPI-to-TypeScript compatibility gate | hand-maintained duplicate types rejected |
| OpenAPI parser | @redocly/openapi-core | 1.34.22 | stable parser used by contract generation | floating transitive resolution rejected |
| archive dependency override | adm-zip | 0.6.0 | patched transitive archive handling | an older vulnerable transitive version rejected |
| glob dependency override | minimatch | 11.0.10 | patched contract-tool glob matching | an older vulnerable transitive version rejected |
| CSS dependency override | postcss | 8.5.23 | patched CSS processing | an older vulnerable transitive version rejected |
| image dependency override | sharp | 0.35.3 | patched browser-gate image processing | an older vulnerable transitive version rejected |

## Resources

Training and foundation inference run only in the declared GPU environment. The canonical bake writes compact derived artifacts and model evidence; raw datasets and large checkpoints stay in external data and model roots. CI runs lint, unit tests, contract checks, committed-artifact verification, and the web build; it never trains and never regenerates canonical science.

The current browser bundle includes the optional local SlimSAM runtime and is materially larger than the precomputed workbench alone. The local lane is separated by design: precomputed artifacts expose all 16 methods, while an uploaded image exposes only SlimSAM and the three validated JavaScript classical engines C1, C3, and C4.

| stage | memory | disk | time | where it runs |
|---|---|---|---|---|
| bake | bounded by one image batch and the declared worker count | external dataset root plus compact manifests | measured by each run record, never inferred from CI | workstation |
| learned training | GPU memory bounded by the recorded batch and model configuration | external checkpoints plus compact promoted release bundle | recorded per seed and epoch in each run.json | CUDA workstation |
| canonical batch inference and evaluation | one model and one case batch at a time | committed compact metrics and showcase labels; heavy intermediates external | recorded per method and case in benchmark artifacts | workstation |
| tests | bounded local processes with no training | temporary files under the declared temporary root | reported by pytest and CI | workstation and CI |
| build | Node process plus the optional ONNX Runtime web payload | approximately 24 MB WASM plus the static application and copied artifacts | reported by Vite in each build | workstation and CI |
| browser gate | one local static server and controlled Chromium contexts | captures under the declared gate output root | reported per state by the shell gate | workstation; selected bounded routes in CI |
| deploy | no server memory owned by FrothSeg | immutable GitHub Pages payload | publish completes in the Pages workflow | GitHub Pages |

## Lanes

- Offline processing ingests or generates cases, verifies sources, constructs leakage-safe splits, trains or calibrates models, performs batch inference, evaluates the shared protocol, and exports evidence.
- Replay loads committed still and temporal artifacts with provenance and digest checks. It performs no scientific recomputation.
- Local interaction accepts a user image and runs only the explicitly bundled engines. It reports measurements but never reports accuracy without truth.
- Native prompted video is kept separate from framewise unprompted segmentation because its identity initialization and task are different.
- Adjacent-domain evaluation remains separate from flotation-froth evaluation in data, labels, tables, claims, and release gates.

## Method ladder

| id | tier | method | acceptance criterion | gate |
|---|---|---|---|---|
| C1 | classical | Otsu threshold plus connected components | executable on every held-out case with deterministic labels and recorded timing | tests/test_pipeline.py and data/derived/method-benchmark.json |
| C2 | classical | Gradient immersion watershed | executable on every held-out case with the declared marker-free flooding behavior | tests/test_classical_research.py |
| C3 | classical | Marker-controlled watershed | negated-intensity flooding and the selected residual depth reproduce the committed reserve evidence | verification/r3-classical-tier.json |
| C4 | classical | Distance-transform watershed | exact Euclidean distance markers and watershed reproduce the committed benchmark | tests/test_classical_research.py |
| C5 | classical | H-minima watershed | the declared distance-surface depth and reserve result are reproducible | verification/r3-classical-tier.json |
| C6 | classical | SLIC plus region-adjacency merge | uses real SLIC and RAG merging and preserves the measured negative result | tests/test_classical_research.py |
| C7 | classical | Lamella-valley constrained watershed | dark-seam markers and constrained flooding reproduce the reserve-confirmed result and cost | verification/phase1-adoption.json |
| L1 | sota | Boundary and distance U-Net with watershed | train, checkpoint, infer, evaluate and export with ONNX parity | tests/test_learned_registry.py and models/unet-watershed-v1 |
| L2 | sota | Deep-marker watershed | distinct multitask graph, checkpoint, held-out evidence and batch inference | tests/test_multitask_models.py |
| L3 | sota | GC-FSegNet reproduction | distinct graph and common-protocol held-out evidence | tests/test_multitask_models.py |
| L4 | sota | StarDist 2D | official engine, recorded fine-tuning, checkpoint provenance and held-out inference | tests/test_learned_registry.py |
| L5 | sota | Cellpose-SAM | official engine and checkpoint provenance with common-protocol evidence | data/derived/method-benchmark.json |
| L6 | sota | YOLO instance segmentation | official Ultralytics engine, trained weights and common-protocol evidence | tests/test_learned_registry.py |
| L7 | sota | SAM 2.1 prompted image and video propagation | official predictor with prompt protocol and native-video results kept out of unprompted ranking | tests/test_temporal_bake.py |
| BS-1 | beyond | LamellaStar ensemble | exceed the strongest replicated method by more than the predeclared ensemble-spread margin while preserving boundary and size evidence | verification/n1-preregistered-ablation.json and verification/p1-ensemble-spread.json |
| BS-2 | beyond | RadialLamella | exceed reproduced N1 on development by the declared 0.03744 margin while preserving condition stability; retain the null without test or reserve access | research/frontier/radial_lamella/DEVELOPMENT_RESULT.json and research/frontier/radial_lamella/test_radial.py |
| BS-3 | beyond | LamellaRefine | pass a preregistered seam-oracle mechanism gate, exceed both N1 and official Cellpose-SAM on development by 0.03744, then clear paired fresh-generation confirmation and preservation gates | research/frontier/lamella_refine/PREREGISTRATION.md and docs/design/features/lamella-refine/validation.md |
| BS-4 | beyond | InstanceVector | pass a fixed exact-target representation and decoder oracle before training, then clear common development and fresh confirmation gates | research/frontier/instance_vector/PREREGISTRATION.md and research/frontier/instance_vector/MECHANISM_RESULT.json |
| BS-5 | beyond | AffinityGraph | learn local right/down same-instance affinities, then exceed both comparators while preserving boundary, morphometry, topology, and every condition | research/frontier/affinity_graph/PREREGISTRATION.md and research/frontier/affinity_graph/DEVELOPMENT_RESULT.json |
| BS-6 | beyond | AffinityGuard | select between frozen N1 and AffinityGraph only if the fixed comparator-preservation feasibility bound can be met | research/frontier/affinity_guard/PREREGISTRATION.md and research/frontier/affinity_guard/FEASIBILITY_RESULT.json |
| BS-7 | beyond | MorphAffinity | apply a foreground-preserving Cellpose-consensus repair and truth-free selector, then pass fresh development and separately custodied confirmation | research/frontier/morph_affinity/PREREGISTRATION.md |
| BS-8 | beyond | ParetoRouter | learn a truth-free group-cross-fitted case router over frozen N1, Cellpose-SAM, and MorphAffinity arms; require a complete working mechanism pass before any fresh protected protocol | research/frontier/pareto_router/PREREGISTRATION.md and docs/design/features/pareto-router/validation.md |
| BS-9 | beyond | ConstraintDistill | distill a training-fold constrained arm allocation into a truth-free selector with a fine-risk preservation head, then require independent development and confirmation | research/frontier/constraint_distill/PREREGISTRATION.md and docs/design/features/constraint-distill/validation.md |

## Cases

The synthetic generator covers fine and coarse populations, nominal polydispersity, glare, defocus, low light, high loading, edge framing, fast motion, bursting topology, and thin watery froth. Each case is a deterministic function of its specification and seed, with the renderer labels serving as exact instance truth. Latent geometry groups, not rendered appearance twins, are the split unit.

Five temporal sequences contain eight registered frames each. Exact synthetic identities support tracking and event metrics. The showcase excludes the empty control from the presentation selector while retaining controls in the benchmark and methodology.

BBBC038 supplies licensed real adjacent-domain images and expert instance masks. Its `domain: adjacent` registry field is load-bearing and prevents the release gate from treating nuclei as froth.

## Oracles

- Artifact contracts require the registry, case set, method matrix, digests, and version stamps to agree.
- Synthetic truth is exact because labels are produced before appearance rendering.
- Split isolation is checked at latent-group level.
- Model exports require numerical parity against their native checkpoints.
- Common-protocol AP, AP50, PQ, boundary F, count error, d32 error, and size-distribution distance are recomputed from prediction and truth.
- Temporal identity and event metrics are recomputed from registered truth rather than read from display text.
- Adjacent-domain and synthetic-domain rows never combine into a single headline score.

## Beyond the state of the art

BS-1 is LamellaStar, a gated encoder-decoder with foreground, boundary, distance, and centre fields decoded by marker-controlled watershed. Its hypothesis is that explicitly learning both cap support and lamella structure reduces the merges of radial-only models while retaining a compact non-iterative inference graph. The confirmatory criterion is stronger than a single mean: the ensemble must exceed the best replicated method by more than independently measured ensemble-to-ensemble spread, preserve boundary and bubble-size evidence, and remain honest under a separately declared transfer protocol.

The synthetic test mean is AP 0.5186 versus 0.5099 for Cellpose-SAM. The independent spread study measured 0.0118, larger than the 0.0087 margin, so the superiority criterion is not met and no superiority claim is made. The negative transfer result is also retained: the fresh adjacent-domain split gives AP 0.0446. The method remains implemented, trained, exported, documented, and publishable as a partial result. Further proposed methods require a preregistered clean surface and cannot reinterpret the consumed test split.

BS-2 RadialLamella tested whether direct radial polygon proposals could address N1's merge and split errors. Its three 120-epoch GPU members completed, but development AP was 0.07490625 versus reproduced N1 at 0.5240. It reduced fine-froth merges and coarse-froth splits while failing the AP margin and per-condition stability gate. The result is retained as a negative; no test, generation-1 reserve, or generation-2 reserve was opened, and it does not satisfy the beyond-SOTA delivery criterion.

BS-3 LamellaRefine is a retained mechanism null, not an accepted method. Its calibration-only truth-guided seam substitution increased AP from 0.53165625 to 0.60553125, reduced fine merges from 65.5 to 45.5, and reduced coarse splits from 6.5 to 5.0. Exact-boundary F nevertheless decreased from 0.62330625 to 0.62054375, failing the fixed gain of 0.05. It stopped before CUDA, training, development, or confirmation. Generation 3 remains sealed-unspent and unopened.

BS-4 InstanceVector is also a retained pre-GPU mechanism null. Its exact centroid-relative displacement representation and fixed decoder produced AP 0.21946875 against N1 at 0.53165625 and failed every boundary, topology, d32, and BSD clause. Generation 4 remains sealed-unspent and unopened.

BS-5 AffinityGraph passed its exact-target oracle and trained three 100-epoch GPU members. Development AP reached 0.57609375 against N1 at 0.52403125 and Cellpose-SAM at 0.508875, with positive paired lower bounds. The result still failed full admission because d32 error, BSD distance, condition floors, and the Cellpose-SAM coarse-split clause were worse. Generation 5 remains sealed-unspent and unopened.

BS-6 AffinityGuard stopped at design feasibility. A per-case selector over only N1 and AffinityGraph has a best possible mean of 0.5 coarse splits on the registered coarse cases, while the fixed Cellpose-SAM comparator has 0. The method therefore cannot satisfy its own no-worse-than-either-comparator clause, so no implementation or generation-6 surface was created.

BS-7 MorphAffinity is a retained negative calibration result, not an accepted method. Its best configuration improved calibration AP to 0.594265625 versus N1 at 0.53078125 and Cellpose-SAM at 0.515703125, but failed four mandatory preservation clauses: d32 error, bubble-size-distribution distance, fine-froth merges, and the N1 condition floor. The one-shot calibration is terminal. Fresh generation 7 development and generation 8 confirmation remain sealed-unspent, and neither may be opened for this candidate. No superiority statement or product-registry promotion is permitted.

BS-8 ParetoRouter is a retained negative working-mechanism result, not an accepted method. Its deterministic group-cross-fitted router reached AP 0.670121875 versus N1 at 0.575215625 and Cellpose-SAM at 0.5099625, while passing boundary, BSD, and both condition-floor clauses. It nevertheless failed mandatory d32, fine-froth merge, and coarse-froth split preservation. The terminal mechanism null prohibits protected-surface design or creation; no test, reserve, generation-9, or generation-10 data was read or created.

BS-9 ConstraintDistill replaces independent metric regression with training-fold mixed-integer feasible allocations and distills those allocations into a truth-free selector. A fixed auxiliary fine-risk head can select Cellpose-SAM only when all three members agree. The authenticated working mechanism passed all eight clauses but remained exploratory. An unprotected smoke then found a CUDA-order defect before protected access; generations 9 and 10 remain sealed-unspent and are retained as aborted evidence. After the committed CPU-only binding correction, generation 11 development passed every fixed clause. Generation 12 independently confirmed AP 0.604515625 versus N1 at 0.5291171875 and Cellpose-SAM at 0.51358984375. The paired lower bounds were 0.06958203125 and 0.08465615234375, above the registered zero and 0.011828125 thresholds, and every boundary, morphometry, topology, and condition clause passed. The method satisfies the synthetic proposed-method criterion and is now integrated as the confirmed offline N9 method across the production registry, 1,024-cell held-out benchmark, 192-pair still replay, 80-pair temporal matrix, documentation, notebooks, and manuscripts. No plant-accuracy claim follows without accepted real froth evidence.

## Novel contributions

NC-1 is the product's complete still and temporal evidence contract: 16 executable methods under a single method registry, 1,024 held-out still evaluations, 640 temporal prediction frames, explicit separation of 15 framewise methods from one native prompted-video method, provenance, and compact replay artifacts. The contribution is the integrated reproducible scientific product and protocol, not a claim that a benchmark protocol alone is a new segmentation method.

## Deploy driver

GitHub Pages is selected because the production surface replays immutable artifacts and runs only bounded client-side methods. It needs no credential, training worker, queue, database, or scientific API. The custom domain is `frothseg.fasl-work.com`; the workflow builds only after artifact, contract, content, unit, and browser checks. Canonical science is prepared offline and committed before deployment.

## Risks and kill criteria

- If a published result cannot be traced to a source, split, method version, checkpoint, and metric implementation, the artifact is refused.
- If the still or temporal matrix loses a registered method-case cell, completeness fails.
- If learned export parity fails, the exported model is not published.
- If adjacent-domain evidence appears as froth evidence, the release fails.
- If the browser offers a method it does not actually execute, the UI gate fails and the method is removed from the local selector.
- If a method cannot meet the declared research criterion, the negative result remains and the claim stays false.
- If a page, tab, story step, focus route, language, or theme is unreachable or visually clipped, deployment is blocked.
- If a licensed calibrated real froth held-out set is absent, no plant-accuracy statement is permitted.

## ADR fit

| ADR | rule | carried by |
|---|---|---|
| ADR-0057 | product archetype, contracts, pipelines and lanes | template 0.15.019 base files plus FrothSeg domain pipeline |
| ADR-0058 | in-app architecture explanation | frontend architecture configuration and shell modal |
| ADR-0069 | complete processing, training, inference, evaluation, export, replay and live separation | data-pipeline/fslab, scripts, models, data/derived and tests |
| ADR-0070 | workbench Focus mode preserves case and method context | `/focus/:laneKind/:caseId` and focus-flow browser gate |
| ADR-0071 | viewport workbench, one control rail and dominant instrument | workbench CSS, instrument-fit and 50-percent gates |
| ADR-0074 | CI never trains or generates canonical science | .github/workflows/ci.yml and check_ci_budget.py |
| ADR-0075 | requirements name executable gates | docs/design/features and check_sdd.py |
| ADR-0078 | base rules remain in template and shell | .template-version 0.15.019 and exact shell 0.26.7 |
| ADR-0080 | dimensioned contracts and explicit missing-data behavior | this SDD, docs/contracts and two-sided tests |
| ADR-0082 | six linked visualization purposes and a four-step guided story | visualization catalog, product.json routes and story browser gate |
