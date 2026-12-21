# Operational boundaries

## What the repository supports

FrothSeg is a complete research and engineering repository for instance segmentation evidence. It can generate or import grouped data, validate provenance and calibration, construct leakage-safe splits, train or fine-tune the implemented learned methods, run every registered method in batch, evaluate still and temporal outputs under shared metric contracts, export masks and morphometry, and build a static companion site from committed results.

The primary operator is an engineer or researcher who needs a reproducible comparison, not only a web visitor. The web is a companion surface for selected cases, all precomputed method results, temporal analysis, documentation, and bounded local experimentation. It is not the place where canonical models are trained or the benchmark is recomputed.

## Offline analysis workflow

An offline study begins by registering the source and its licence, then importing or generating records with stable sample and group identities. The split builder keeps related observations together. Training and validation update and select model weights; calibration selects thresholds or decoders; test is read once after those choices are fixed. Batch inference writes labelled instances and model-specific evidence. Evaluation joins these predictions with truth to produce instance, boundary, topology, morphometry, calibration, robustness, runtime, and temporal measures.

`python -m fslab.pipeline infer` provides the per-file inference route for supported offline methods. Training entry points live under `data-pipeline/fslab/learning` and the foundation runners under `data-pipeline/fslab/foundation`. Method-specific run manifests record configuration, device, versions, checkpoint or weight digest, and evaluation. Heavy caches and checkpoints use the configured external roots and are not created in CI.

## Replay and local interaction

The precomputed lane is intentionally broad. It displays canonical results for all 16 registered methods on the 12 selected non-empty still cases and all methods on the five temporal sequences. The 13-case diagnostic benchmark also retains the empty control even though that control is excluded from the presentation selector. Selecting a case or method changes the evidence without removing analysis tabs. The sequence workbench preserves frame, identity, event, comparison, provenance, and export views; encoded video is a continuous preview of the canonical frames, not a replacement for them.

The upload lane is intentionally narrow. It runs only the methods actually bundled and validated for browser execution: C1, C3, C4, and the light mask engine. Processing is local to the browser. Because an uploaded image has no reference annotation, the lane reports predicted instances and measurements but does not report accuracy. Offline-only methods remain visible through replay and command guidance rather than a false browser surrogate.

## Supported decisions

The product supports method comparison under the declared synthetic protocol, inspection of failure mechanisms, reproduction of committed evidence, sensitivity analysis on grouped data, export of instance masks and pixel-unit morphometry, and preparation of a site-specific validation study. It can help an engineer determine whether errors are dominated by merges, splits, contour displacement, calibration, transfer, or temporal association.

It can also serve as a reference implementation for data and model governance. The source registry, split contract, model manifests, artifact catalog, and negative-result retention show how to preserve provenance across a scientific pipeline. The adjacent-domain lane demonstrates that a real dataset can be useful without being mislabelled as target-domain validation.

## Unsupported decisions

FrothSeg is not a plant-control system, recovery estimator, reagent recommendation engine, safety interlock, or certified measurement instrument. The repository contains no accepted real froth holdout and therefore makes no claim of plant accuracy. Synthetic results and adjacent microscopy results cannot establish flotation performance. A web upload result without truth cannot select the most accurate method for that image.

Physical units require traceable scale. When `mm_per_px` is absent, D10, D50, D90, D32, velocity, and area remain in pixel-derived units. A nominal bubble size must not be inserted to make the display look physical. Temporal results from prompted propagation must not be compared as automatic discovery without preserving the prompt protocol.

## Requirements for a site study

A credible plant evaluation requires source ownership or an adequate licence, an annotation protocol with per-bubble instance masks, campaign or acquisition grouping, representative operating regimes, camera and optical metadata, a traceable scale where physical morphometry is claimed, and a protected holdout not used for threshold selection. Annotation quality should be checked through independent review or inter-annotator evidence. The deployment decision should define latency, availability, drift, false-merge and false-split tolerances, and operator response before observing the final holdout.

After deployment, monitoring must separate input drift, prediction drift, and confirmed performance drift. New data cannot be folded into the old test and still be called untouched. A new operating domain needs a new versioned source and evaluation surface.

## Security, privacy, and licensing

Raw private plant images stay outside Git and outside the static site. The browser upload lane does not send images to a FrothSeg server. Exported evidence must retain the source licence and domain. Official engines remain subject to their own licences; notably, Ultralytics distribution requires review of its AGPL or enterprise terms. Model and data permission are separate decisions.

## Acceptance checklist

Before using an output, verify the source and domain, group-safe split, method and checkpoint identity, decoder calibration, units, missing-data handling, and the exact metric protocol. Then inspect both aggregate and condition-level failure evidence. The applicable gates include `tests/test_data_sources.py`, `tests/test_dataset_splits.py`, `tests/test_release_evidence.py`, `scripts/check_artifacts.py`, and the rendered workbench gates. A successful build proves the application is coherent; it does not expand the scientific claim.
