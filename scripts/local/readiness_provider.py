"""Product-specific readiness admission for FrothSeg.

The generic template example has a different manifest and model contract. FrothSeg admits a checkout only when
its complete still-image, held-out benchmark, temporal, and model-record surfaces agree. This module is loaded by
``scripts/check_readiness.py`` and intentionally uses only the standard library.
"""
from __future__ import annotations

import json
from pathlib import Path


EXPECTED_METHODS = 16
EXPECTED_TEST_SAMPLES = 64
EXPECTED_CELLS = EXPECTED_METHODS * EXPECTED_TEST_SAMPLES
EXPECTED_CASES = 13
EXPECTED_SEQUENCES = 5
EXPECTED_FRAMES = 8
EXPECTED_PREDICTION_FRAMES = EXPECTED_METHODS * EXPECTED_SEQUENCES * EXPECTED_FRAMES
MODEL_RECORDS = (
    "cellpose-sam-cpsam-v2",
    "constraint-distill-v1",
    "deep-marker-watershed-v1",
    "gc-fsegnet-v1",
    "lamellastar-v1",
    "sam2-1-hiera-tiny",
    "stardist-froth-v1",
    "unet-watershed-v2",
    "yolo-froth-seg-v1",
)


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"required JSON is absent or invalid: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"required JSON is not an object: {path}")
    return value


def _artifact_entries(manifest: dict) -> list[dict]:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"case {manifest.get('case_id')!r} has no named artifact map")
    entries = [value for value in artifacts.values() if isinstance(value, dict)]
    if len(entries) != len(artifacts):
        raise ValueError(f"case {manifest.get('case_id')!r} has a malformed artifact entry")
    return entries


def _validate_case_artifacts(root: Path) -> None:
    derived = root / "data" / "derived"
    index = _read_json(derived / "manifests" / "index.json")
    cases = index.get("cases")
    if index.get("n_cases") != EXPECTED_CASES or not isinstance(cases, list) or len(cases) != EXPECTED_CASES:
        raise ValueError(f"canonical case index must contain {EXPECTED_CASES} cases")
    seen: set[str] = set()
    for entry in cases:
        if not isinstance(entry, dict) or not isinstance(entry.get("manifest_path"), str):
            raise ValueError("canonical case index has a malformed entry")
        manifest = _read_json(derived / entry["manifest_path"])
        case_id = str(manifest.get("case_id", ""))
        if not case_id or case_id in seen or case_id != entry.get("case_id"):
            raise ValueError(f"canonical case identity drift at {entry.get('manifest_path')}")
        seen.add(case_id)
        for artifact in _artifact_entries(manifest):
            rel = artifact.get("path")
            size = artifact.get("bytes")
            if not isinstance(rel, str) or not isinstance(size, int):
                raise ValueError(f"case {case_id!r} has an artifact without path and byte count")
            path = derived / rel
            if not path.is_file() or path.stat().st_size != size or size <= 0:
                raise ValueError(f"case {case_id!r} artifact is absent, empty, or byte-drifted: {rel}")


def _validate_benchmark(root: Path) -> None:
    benchmark = _read_json(root / "data" / "derived" / "method-benchmark.json")
    coverage = benchmark.get("coverage")
    methods = benchmark.get("methods")
    expected = {
        "expected_methods": EXPECTED_METHODS,
        "expected_test_samples": EXPECTED_TEST_SAMPLES,
        "expected_cells": EXPECTED_CELLS,
        "observed_cells": EXPECTED_CELLS,
        "complete": True,
    }
    if not isinstance(coverage, dict) or any(coverage.get(key) != value for key, value in expected.items()):
        raise ValueError("held-out benchmark coverage is incomplete or inconsistent")
    if not isinstance(methods, list) or len(methods) != EXPECTED_METHODS:
        raise ValueError(f"held-out benchmark must contain {EXPECTED_METHODS} methods")
    ids = [method.get("id") for method in methods if isinstance(method, dict)]
    if len(ids) != EXPECTED_METHODS or len(set(ids)) != EXPECTED_METHODS:
        raise ValueError("held-out benchmark method identities are malformed or duplicated")
    for method in methods:
        test = method.get("test") if isinstance(method, dict) else None
        if method.get("state") != "implemented" or not isinstance(test, dict) or test.get("n") != EXPECTED_TEST_SAMPLES:
            raise ValueError(f"method {method.get('name')!r} lacks the complete untouched-test record")


def _validate_temporal(root: Path) -> None:
    manifest = _read_json(root / "data" / "derived" / "showcase" / "temporal" / "manifest.json")
    expected = {
        "sequence_count": EXPECTED_SEQUENCES,
        "frames_per_sequence": EXPECTED_FRAMES,
        "prediction_method_count": EXPECTED_METHODS,
        "prediction_frame_count": EXPECTED_PREDICTION_FRAMES,
        "complete": True,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("temporal showcase coverage is incomplete or inconsistent")
    sequences = manifest.get("sequences")
    if not isinstance(sequences, list) or len(sequences) != EXPECTED_SEQUENCES:
        raise ValueError(f"temporal showcase must contain {EXPECTED_SEQUENCES} sequences")
    for sequence in sequences:
        predictions = sequence.get("predictions") if isinstance(sequence, dict) else None
        frames = sequence.get("frames") if isinstance(sequence, dict) else None
        if not isinstance(frames, list) or len(frames) != EXPECTED_FRAMES:
            raise ValueError(f"sequence {sequence.get('case_id')!r} does not contain {EXPECTED_FRAMES} source frames")
        if not isinstance(predictions, list) or len(predictions) != EXPECTED_METHODS:
            raise ValueError(f"sequence {sequence.get('case_id')!r} does not contain {EXPECTED_METHODS} method results")
        for prediction in predictions:
            pred_frames = prediction.get("frames") if isinstance(prediction, dict) else None
            if not isinstance(pred_frames, list) or len(pred_frames) != EXPECTED_FRAMES:
                raise ValueError(f"temporal prediction {prediction.get('method_id')!r} is incomplete")


def _validate_models(root: Path) -> None:
    models = root / "models"
    for folder in MODEL_RECORDS:
        record = _read_json(models / folder / "run.json")
        if not record:
            raise ValueError(f"model release record is empty: {folder}/run.json")


def validate(root: Path) -> bool:
    """Return true only for a complete, internally consistent FrothSeg release surface."""
    root = Path(root).resolve()
    _validate_case_artifacts(root)
    _validate_benchmark(root)
    _validate_temporal(root)
    _validate_models(root)
    return True
