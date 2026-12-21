"""CPU-only exact-target mechanism oracle for AffinityGraph."""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from fslab.learning.multitask_models import probabilities_to_instances  # noqa: E402
from fslab.science.segment import full_instance_metrics, mask_ap  # noqa: E402
from research.frontier.instance_vector.oracle import n1_probabilities  # noqa: E402

from .admission import aggregate_rows, mechanism_admission  # noqa: E402
from .model import CALIBRATION_GRID, decode_instances, training_targets  # noqa: E402
from .protocol import (  # noqa: E402
    StoragePolicy,
    _sha256,
    atomic_write_json,
    code_hashes,
    record_oracle,
    verify_sealed_surface,
)
from .working_data import build_working_cache, select_split, verify_working_cache  # noqa: E402


def _rows(predictions, surface) -> list[dict]:
    rows = []
    for index, prediction in enumerate(predictions):
        rows.append(
            {
                "sample_id": str(surface["sample_ids"][index]),
                "group_id": str(surface["group_ids"][index]),
                "condition_id": str(surface["conditions"][index]),
                "appearance_index": int(surface["appearance_indices"][index]),
                "failed": False,
                **full_instance_metrics(
                    prediction, surface["labels"][index], boundary_tolerance_px=1e-9
                ),
            }
        )
    return rows


def _negative(output: Path, report: dict) -> dict:
    if report["admission"]["passed"]:
        raise RuntimeError("passed N5 oracle cannot be recorded as negative")
    path = output / "oracle-negative.json"
    seal = output / "oracle-negative.seal.json"
    if path.exists() or seal.exists():
        raise RuntimeError("N5 oracle negative is already frozen")
    document = {
        **report,
        "state": "negative-mechanism",
        "confirmation_seal_sha256": _sha256(output / "confirmation-g5.seal.json"),
        "code_sha256": code_hashes(),
    }
    atomic_write_json(path, document)
    atomic_write_json(
        seal,
        {
            "schema": "frothseg.affinity-graph-oracle-negative-seal/v1",
            "report_sha256": _sha256(path),
        },
    )
    return document


def run(*, output: Path) -> dict:
    output = StoragePolicy.production().validate_output(output)
    sealed = verify_sealed_surface(output)
    if sealed["seal"]["state"] != "sealed-unspent":
        raise RuntimeError("N5 oracle requires sealed-unspent generation 5")
    build_working_cache(output)
    manifest, cache = verify_working_cache(output)
    calibration = select_split(cache, "calibration")
    _, indices = np.unique(calibration["group_ids"], return_index=True)
    representatives = {key: value[np.sort(indices)] for key, value in calibration.items()}
    if len(representatives["images"]) != 32:
        raise RuntimeError("N5 oracle requires exactly 32 calibration group representatives")
    probabilities, base_hashes = n1_probabilities(representatives["images"])
    n1_run = json.loads((ROOT / "models/lamellastar-v1/run.json").read_text())
    settings = n1_run["calibration"]
    baseline_predictions = [
        probabilities_to_instances(
            probability,
            **{
                key: settings[key]
                for key in (
                    "foreground_threshold",
                    "boundary_threshold",
                    "marker_threshold",
                    "min_distance",
                    "center_weight",
                )
            },
        )
        for probability in probabilities
    ]
    baseline = aggregate_rows(_rows(baseline_predictions, representatives), split="calibration")
    exact_fields = np.stack([training_targets(labels) for labels in representatives["labels"]])
    names = tuple(CALIBRATION_GRID)
    best = {"mean_ap": -1.0, "configuration": None, "predictions": None}
    for values in itertools.product(*(CALIBRATION_GRID[name] for name in names)):
        configuration = dict(zip(names, values, strict=True))
        predictions = [decode_instances(fields, **configuration) for fields in exact_fields]
        mean_ap = float(
            np.mean(
                [
                    mask_ap(prediction, truth)["ap"]
                    for prediction, truth in zip(
                        predictions, representatives["labels"], strict=True
                    )
                ]
            )
        )
        if mean_ap > best["mean_ap"]:
            best = {
                "mean_ap": mean_ap,
                "configuration": configuration,
                "predictions": predictions,
            }
    oracle = aggregate_rows(_rows(best["predictions"], representatives), split="calibration")
    verdict = mechanism_admission(baseline, oracle)
    import torch

    report = {
        "schema": "frothseg.affinity-graph-mechanism-oracle/v1",
        "surface": "32 calibration group representatives; generation 5 remained encrypted and unopened",
        "cache": {"path": manifest["archive"]["path"], "sha256": manifest["archive"]["sha256"]},
        "base_member_hashes": base_hashes,
        "configuration": best["configuration"],
        "baseline": {key: value for key, value in baseline.items() if key != "rows"},
        "oracle": {key: value for key, value in oracle.items() if key != "rows"},
        "admission": verdict,
        "environment": {
            "python": platform.python_version(),
            "sys_executable": sys.executable,
            "torch": torch.__version__,
            "cuda_initialized": torch.cuda.is_initialized(),
            "launch_command": "python -m research.frontier.affinity_graph.oracle",
        },
    }
    return record_oracle(output, report) if verdict["passed"] else _negative(output, report)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    report = run(output=parser.parse_args().output)
    print(json.dumps({"admission": report["admission"], "configuration": report["configuration"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
