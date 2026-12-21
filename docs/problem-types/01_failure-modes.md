# Froth segmentation failure modes

## The problem is instance separation

Froth segmentation is not only foreground extraction. A useful result must assign a separate identity to each visible bubble cap so that count, area, equivalent diameter, size distribution, motion, and birth or coalescence events remain meaningful. A binary foreground mask can look plausible while joining many touching bubbles. Conversely, an aggressive marker detector can preserve count by splitting one large cap into several false instances.

The product therefore treats error mechanisms as a vector, not a rank. Its reports pair instance AP with exact-boundary measures, merge and split counts, count error, D10/D50/D90 and D32 error, size-distribution distance, calibration, and temporal identity measures.

## Optical failure mechanisms

Dry froth may show thin dark lamellae around bright caps. Wet or highly loaded froth can suppress those seams until adjacent caps differ by only a shallow valley. Glare creates saturated islands that resemble centres or holes. Defocus removes narrow boundaries and broadens highlights. Motion blur turns a local seam into an oriented intensity ramp. Low exposure and sensor noise reduce the signal-to-noise ratio precisely at the weakest boundaries. Fine bubble clouds approach the sampling limit, while very coarse caps can be truncated by the frame.

These mechanisms interact. A global threshold may fragment a cap around glare and merge it elsewhere. A distance-transform watershed can produce useful markers in isolated convex objects but miss flat or truncated interiors. H-minima and marker-controlled variants depend on the topology of the chosen surface. Superpixels can regularize noise while imposing boundaries unrelated to lamellae.

## Representation and decoder failures

Dense learned methods separate feature learning from instance decoding. Foreground, boundary, distance, and centre fields may each look smooth while their combination produces the wrong marker count. Too few markers create merges; too many create splits. A threshold selected on the test set hides this instability, so FrothSeg selects thresholds on calibration only and freezes them before test.

StarDist represents each instance by radial distances from a centre. This is efficient for roughly star-convex objects but can fail on strongly truncated, concave, or poorly centred caps. YOLO segmentation first detects instances and then predicts masks; missed detections limit recall even if the masks of detected objects are sharp. Automatic foundation-mask generation may return high-quality masks for a small subset while missing much of a dense field. Prompted video propagation answers yet another question: given identities in frame one, can the model preserve them? It does not measure automatic discovery.

## Metric disagreement

A high boundary F score can coexist with a poor instance score when most visible edges are close to truth but missing junctions join neighbours. Mean AP can improve by correcting common medium bubbles while a rare coarse condition deteriorates. Correct count can coexist with wrong morphometry if boundaries move inward and outward in compensating ways. Temporal IDF1 can be high for stable objects while birth detection remains poor.

This is why the acceptance surface includes per-condition results and topology counts. A proposed method cannot be admitted from mean AP alone. It must meet its preregistered margin and preservation clauses, and it must not hide a condition-specific collapse.

## Data and transfer failures

Synthetic truth is exact, but the renderer is not a plant. A method can exploit its highlight model, seam contrast, object shape prior, or noise process. The adjacent BBBC038 lane is real imagery with exact instance masks, yet it is microscopy rather than flotation. A gain or loss there is evidence about transfer behaviour, not froth accuracy.

Plant deployment adds camera fouling, illumination drift, changing pulp chemistry, scale changes, compression, vibration, and operating regimes absent from a static generator. It also adds sampling bias: neighbouring frames are highly dependent. Site validation therefore needs campaign-level grouping, traceable scale, representative operating windows, and a protected holdout owned by the site.

## Temporal failures

Framewise segmentation can be correct while identity association switches two touching bubbles. A persistent mask can retain an identity after the physical bubble has burst. Optical flow can be locally accurate while event logic creates false births from short tracks. Compressed preview video may also alter pixels and is never the measurement source. The temporal evaluator operates on canonical PNG frames, labels, prediction identities, and event records.

## Diagnostic workflow

When a result fails, inspect it in this order:

1. Confirm source, domain, split, group, calibration, and method version.
2. Compare source, truth, prediction, boundary-error view, and merge/split counts.
3. Inspect marker or confidence fields and the frozen decoder parameters.
4. Compare count and size-distribution error to decide whether topology or contour placement dominates.
5. For sequences, inspect identity assignments, fragmentations, flow error, and event logs frame by frame.
6. Reproduce the same case through the offline runner; do not use the browser replay as a scientific recomputation.

The canonical cases deliberately cover fine and coarse populations, normal polydispersity, glare, defocus, low light, high loading, edge framing, fast motion, bursting, and watery froth. The empty control remains in evaluation even though it is excluded from the main showcase selector. These controls make false positives and failure handling visible.

Relevant implementations and checks are `data-pipeline/fslab/science/segment.py`, `data-pipeline/fslab/temporal.py`, `tests/test_r3_classical_tier.py`, `tests/test_multitask_models.py`, and `tests/test_temporal_sequences.py`.
