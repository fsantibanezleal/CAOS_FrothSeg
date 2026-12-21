"""Evaluate the frozen ConstraintDistill release on test and canonical surfaces."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image

from fslab.learning.constraint_distill import load_constraint_distill
from fslab.learning.data_cache import load_cache, select_split
from fslab.registry import list_cases
from fslab.science.froth_gen import generate
from fslab.science.segment import full_instance_metrics, summarize_metric_rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")


def run(cache_path: Path, model_dir: Path, canonical_output: Path) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("ConstraintDistill benchmark requires CUDA")
    torch.cuda.reset_peak_memory_stats()
    cache = load_cache(cache_path)
    test = select_split(cache, "test")
    predictor = load_constraint_distill(model_dir)
    rows, decisions, timings = [], [], []
    started = time.perf_counter()
    for index, image_u8 in enumerate(test["images"]):
        image = image_u8.astype(np.float32) / 255.0
        item_started = time.perf_counter()
        labels, decision = predictor.predict_with_decision(image)
        timings.append(1000.0 * (time.perf_counter() - item_started))
        rows.append({
            "sample_id": str(test["sample_ids"][index]),
            "condition_id": str(test["conditions"][index]),
            "group_id": str(test["group_ids"][index]),
            **full_instance_metrics(labels, test["labels"][index]),
            "inference_ms": timings[-1],
            "selected_arm": decision["arm"],
            "selection_reason": decision["reason"],
        })
        decisions.append(decision)
    test_seconds = time.perf_counter() - started
    evaluation = summarize_metric_rows(rows, split="test")
    evaluation["mean_inference_ms"] = float(np.mean(timings))
    evaluation["p95_inference_ms"] = float(np.percentile(timings, 95))

    canonical_rows, canonical_decisions = [], []
    canonical_started = time.perf_counter()
    for case in list_cases():
        scene = generate(case.spec)
        labels, decision = predictor.predict_with_decision(scene["image"].astype(np.float32))
        case_dir = canonical_output / "cases" / case.id
        case_dir.mkdir(parents=True, exist_ok=True)
        mask_path = case_dir / "instances.png"
        Image.fromarray(labels.astype(np.uint16), mode="I;16").save(mask_path, optimize=True)
        canonical_rows.append({
            "case_id": case.id,
            **full_instance_metrics(labels, scene["labels"]),
            "selected_arm": decision["arm"],
            "selection_reason": decision["reason"],
            "mask_path": str(mask_path.relative_to(canonical_output)).replace("\\", "/"),
        })
        canonical_decisions.append(decision)
    canonical_seconds = time.perf_counter() - canonical_started
    canonical_summary = summarize_metric_rows(
        [{**row, "condition_id": row["case_id"]} for row in canonical_rows],
        split="canonical-synthetic-diagnostic",
    )
    canonical = {
        "schema": "frothseg.learned-benchmark/v1",
        "method": "constraint_distill",
        "split": "canonical-synthetic-diagnostic",
        "device": "cuda",
        "n_cases": len(canonical_rows),
        "duration_seconds": round(canonical_seconds, 3),
        "mean_ap": canonical_summary["mean_ap"],
        "mean_ap50": canonical_summary["mean_ap50"],
        "mean_pq": canonical_summary["mean_pq"],
        "metric_summary": {key: value for key, value in canonical_summary.items() if key != "cases"},
        "cases": canonical_rows,
        "selection_decisions": canonical_decisions,
    }
    _write_json(canonical_output / "benchmark.json", canonical)

    asset_manifest_path = model_dir / "asset-manifest.json"
    asset_manifest = json.loads(asset_manifest_path.read_text())
    properties = torch.cuda.get_device_properties(0)
    run_manifest = {
        "schema": "frothseg.model-run/v2",
        "method": "constraint_distill",
        "kind": "confirmed-composite-selector",
        "config": {
            "arms": ["lamellastar", "cellpose_sam", "morph_affinity"],
            "router_members": 3,
            "affinity_members": 3,
            "training_size": 192,
            "device": "cuda",
        },
        "provenance": {
            "preregistration": "research/frontier/constraint_distill/PREREGISTRATION.md",
            "confirmation": "research/frontier/constraint_distill/CONFIRMATION_RESULT.json",
            "claim_boundary": "confirmed controlled synthetic; no authentic-froth claim",
        },
        "inference_weights": {
            "path": "asset-manifest.json",
            "bytes": asset_manifest_path.stat().st_size,
            "sha256": _sha256(asset_manifest_path),
            "committed": True,
        },
        "model_bundle": {
            "asset_count": asset_manifest["asset_count"],
            "asset_bytes": asset_manifest["asset_bytes"],
            "asset_closure_sha256": asset_manifest["asset_closure_sha256"],
            "transitive_dependencies": asset_manifest["transitive_dependencies"],
        },
        "dataset_cache_sha256": json.loads(cache_path.with_suffix(".json").read_text())["sha256"],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": properties.name,
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        },
        "test_duration_seconds": round(test_seconds, 3),
        "evaluation": evaluation,
        "selection_decisions": decisions,
        "canonical_diagnostic": {
            key: canonical[key] for key in ("mean_ap", "mean_ap50", "mean_pq")
        },
        "calibration_status": "not-exposed-by-engine",
    }
    _write_json(model_dir / "run.json", run_manifest)
    return run_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("data/cache/learned-v2-192.npz"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/constraint-distill-v1"))
    parser.add_argument(
        "--canonical-output", type=Path,
        default=Path("data/derived/learned/constraint-distill-v1"),
    )
    args = parser.parse_args()
    report = run(args.cache, args.model_dir, args.canonical_output)
    print(json.dumps({
        "mean_ap": report["evaluation"]["mean_ap"],
        "mean_inference_ms": report["evaluation"]["mean_inference_ms"],
        "canonical": report["canonical_diagnostic"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
