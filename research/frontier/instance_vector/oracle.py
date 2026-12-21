"""CPU-only calibration target oracle for InstanceVector."""

from __future__ import annotations

import argparse
import hashlib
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

from fslab.learning.multitask_models import build_model as build_n1, probabilities_to_instances  # noqa: E402
from fslab.science.segment import full_instance_metrics, mask_ap  # noqa: E402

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


def n1_probabilities(images: np.ndarray) -> tuple[np.ndarray, list[str]]:
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("N4 mechanism oracle is CPU-only")
    tensor = torch.from_numpy(images.astype(np.float32)[:, None] / 255.0)
    members, hashes = [], []
    for seed in (20260725, 20260726, 20260727):
        path = ROOT / "models" / "lamellastar-v1" / "members" / f"seed-{seed}" / "weights.npz"
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        with np.load(path) as archive:
            model = build_n1("lamellastar", 24)
            model.load_state_dict({name: torch.from_numpy(archive[name]) for name in archive.files})
        model.eval()
        with torch.inference_mode():
            members.append(np.concatenate([torch.sigmoid(model(tensor[start : start + 8])).numpy() for start in range(0, len(tensor), 8)]))
    stacked = np.clip(np.stack(members), 1e-6, 1 - 1e-6)
    logits = np.log(stacked / (1 - stacked)).mean(0)
    return 1 / (1 + np.exp(-logits)), hashes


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
                **full_instance_metrics(prediction, surface["labels"][index], boundary_tolerance_px=1e-9),
            }
        )
    return rows


def _negative(output: Path, report: dict) -> dict:
    if report["admission"]["passed"]:
        raise RuntimeError("passed N4 oracle cannot be recorded as negative")
    path, seal = output / "oracle-negative.json", output / "oracle-negative.seal.json"
    if path.exists() or seal.exists():
        raise RuntimeError("N4 oracle negative is already frozen")
    document = {
        **report,
        "state": "negative-mechanism",
        "confirmation_seal_sha256": _sha256(output / "confirmation-g4.seal.json"),
        "code_sha256": code_hashes(),
    }
    atomic_write_json(path, document)
    atomic_write_json(seal, {"schema": "frothseg.instance-vector-oracle-negative-seal/v1", "report_sha256": _sha256(path)})
    return document


def run(*, output: Path) -> dict:
    output = StoragePolicy.production().validate_output(output)
    sealed = verify_sealed_surface(output)
    if sealed["seal"]["state"] != "sealed-unspent":
        raise RuntimeError("N4 oracle requires sealed-unspent generation 4")
    build_working_cache(output)
    manifest, cache = verify_working_cache(output)
    calibration = select_split(cache, "calibration")
    _, indices = np.unique(calibration["group_ids"], return_index=True)
    representatives = {key: value[np.sort(indices)] for key, value in calibration.items()}
    if len(representatives["images"]) != 32:
        raise RuntimeError("N4 oracle requires exactly 32 calibration group representatives")
    probabilities, base_hashes = n1_probabilities(representatives["images"])
    n1_run = json.loads((ROOT / "models/lamellastar-v1/run.json").read_text())
    calibration_settings = n1_run["calibration"]
    baseline_predictions = [
        probabilities_to_instances(
            probability,
            **{key: calibration_settings[key] for key in ("foreground_threshold", "boundary_threshold", "marker_threshold", "min_distance", "center_weight")},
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
        mean_ap = float(np.mean([mask_ap(prediction, truth)["ap"] for prediction, truth in zip(predictions, representatives["labels"], strict=True)]))
        if mean_ap > best["mean_ap"]:
            best = {"mean_ap": mean_ap, "configuration": configuration, "predictions": predictions}
    oracle = aggregate_rows(_rows(best["predictions"], representatives), split="calibration")
    verdict = mechanism_admission(baseline, oracle)
    import torch

    report = {
        "schema": "frothseg.instance-vector-mechanism-oracle/v1",
        "surface": "32 calibration group representatives; generation 4 remained encrypted and unopened",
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
            "launch_command": "python -m research.frontier.instance_vector.oracle",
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
