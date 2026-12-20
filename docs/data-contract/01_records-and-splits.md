# Records, calibration, and leakage-safe splits

## Record identity

A scoreable FrothSeg record is an observation plus enough lineage to decide whether it may be trained on, calibrated on, evaluated, redistributed, and measured physically. The minimum identity fields are `sample_id`, `source_id`, `group_id`, image and annotation locators, width, height, split, licence, and a scoreable flag. Synthetic records additionally carry a condition, latent geometry index, appearance index, generator specification, geometry seed, and appearance seed. Temporal records add a sequence or video identifier and a frame index.

`sample_id` names the rendered observation. `group_id` names the strongest dependency shared with other observations. They are intentionally different. Two images rendered from the same bubble geometry with different glare or noise are different samples but the same group. Putting one in training and one in test would measure recognition of shared geometry instead of generalization.

## Split construction

The split unit is the strongest available related-data key. For generated data that key is the latent geometry group. For video it is the whole sequence. For plant data it should be the acquisition campaign, cell, camera interval, or another site key that prevents neighbouring frames and repeated operating states from crossing the boundary. If only a weak proxy is available, the manifest records that limitation instead of presenting it as true acquisition provenance.

The v2 synthetic manifest contains 192 groups and two appearances per group. Its declared image counts are 192 train, 64 validation, 64 calibration, and 64 test. The stages have distinct purposes:

- training updates parameters;
- validation selects checkpoints and monitors optimization;
- calibration selects thresholds and decoder parameters after weights are fixed;
- test supplies one protected final comparison.

The repository's proposed-method studies add separately sealed confirmation generations. Those archives are candidate-owned and cannot be borrowed by another candidate. A failed mechanism or development gate stops before opening the confirmation surface. This is how the implementation prevents a sequence of research attempts from gradually tuning against a nominally unseen set.

## Calibration and units

`mm_per_px` is either a positive, traceable calibration or absent. It is never inferred from expected bubble size. When scale is absent, areas, diameters, motion, and flow remain in pixels or pixels per frame. When scale is present, an equivalent diameter follows from instance area:

```math
d_i = 2\sqrt{A_i/\pi}\,s,
```

where $A_i$ is pixel area and $s$ is millimetres per pixel. The Sauter mean is computed from the instance diameter distribution:

```math
d_{32} = \frac{\sum_i d_i^3}{\sum_i d_i^2}.
```

The formula does not make an uncalibrated image physical. If $s$ is missing, the same statistic is reported in pixels. A downstream consumer must display the unit and must not silently substitute a nominal scale.

## Provenance and licensing

The source registry records origin, retrieval or generation method, licence, redistribution constraints, domain, and hashes where an immutable asset exists. Raw or private material stays outside Git. Committed derived evidence retains source identifiers, configuration, software versions, model receipts, and content digests so that it can be traced without redistributing restricted inputs.

Unknown licensing is a rejection condition, not a placeholder licence. Adjacent-domain BBBC038 data is explicitly marked adjacent even though it is real and openly licensed. That domain field prevents a real microscopy result from satisfying a real-froth gate. Generated froth scenes are exact synthetic truth and remain labelled synthetic in manifests, reports, and the web.

## Ingestion, validation, and missing data

COCO import uses `fslab.data_sources.import_coco_records` and preserves source category and image identifiers. Validation rejects duplicate sample identities, unknown splits, invalid dimensions, missing grouping keys, empty or invalid instance annotations where scoring is required, unverified licences, and nonpositive calibration. Temporal validation additionally rejects duplicate frame indexes and cross-sequence identity ambiguity.

Missing artifacts have declared behaviour. A missing derived record makes that case, benchmark, or view unavailable; the consumer names the absent artifact and does not recompute a convenient substitute. A missing model checkpoint makes inference refuse that model identifier; it does not trigger training inside the web or CI. Failure rows remain in evaluation so that coverage cannot improve by omission.

## Producer and consumer boundaries

The data pipeline owns generation, import, split construction, training cache materialization, and batch evaluation. Model runners consume normalized images and calibration selected under their own run manifest, then emit labels or dense fields under a recorded decoder. `data/derived/**/*.json` is governed by the derived-artifact contract, while `models/**/*` is governed by the model-release contract in `docs/contracts/catalog.md`.

The companion web consumes committed derived artifacts copied into its static payload. It does not read raw datasets, train models, or access external inference services. Upload interaction stays local to the browser and reports measurements without accuracy when no truth exists.

Review the contract with `tests/test_data_sources.py`, `tests/test_dataset_splits.py`, `tests/test_release_evidence.py`, `scripts/check_contracts.py docs/contracts/catalog.md --repo-root .`, and `scripts/check_documents.py`. A contract is valid only when both producers and consumers enforce it.
