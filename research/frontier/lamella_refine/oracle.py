"""Calibration-only, CPU-only truth-guided seam mechanism diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
from pathlib import Path

import numpy as np
from skimage import feature, segmentation

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from fslab.learning.multitask_models import build_model, probabilities_to_instances  # noqa: E402
from fslab.science.segment import full_instance_metrics, mask_ap  # noqa: E402
from .admission import aggregate_rows, mechanism_admission  # noqa: E402
from .model import CALIBRATION_GRID, exact_seam_target  # noqa: E402
from .protocol import (  # noqa: E402
    StoragePolicy,
    _n3_code_hashes,
    atomic_write_json,
    canonical_comparator_bindings,
    record_oracle_evidence,
    verify_sealed_surface,
)
from .working_data import (  # noqa: E402
    SOURCE_CONTRACT_SHA256,
    build_working_cache,
    select_split,
    verify_working_cache,
)

LEARNED_V2_PATH = ROOT / "data/cache/learned-v2-192.npz"
LEARNED_V2_SHA256 = "55b1ddd92237eca931ac242a662e05e97562a9cf749cf71b8f4b96229ba4340e"
LEARNED_V2_BYTES = 14_617_768
NEGATIVE_RESULT = "oracle-negative.json"
NEGATIVE_RESULT_SEAL = "oracle-negative.seal.json"


def _record_negative(output: Path, report: dict) -> dict:
    """Retain a failed mechanism gate without creating CUDA-authorizing evidence."""

    output = Path(output)
    report_path, seal_path = output / NEGATIVE_RESULT, output / NEGATIVE_RESULT_SEAL
    if report.get("admission", {}).get("passed"):
        raise RuntimeError("passed oracle evidence cannot be recorded as a negative")
    if report_path.exists() or seal_path.exists():
        raise RuntimeError("oracle negative evidence is already frozen")
    verified = verify_sealed_surface(output)
    document = {
        **report,
        "state": "negative-mechanism",
        "confirmation_seal_sha256": hashlib.sha256(
            (output / "confirmation-g3.seal.json").read_bytes()
        ).hexdigest(),
        "comparators": verified["seal"]["comparators"],
        "code_sha256": _n3_code_hashes(),
    }
    atomic_write_json(report_path, document)
    atomic_write_json(
        seal_path,
        {
            "schema": "frothseg.lamella-refine-oracle-negative-seal/v1",
            "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "confirmation_seal_sha256": document["confirmation_seal_sha256"],
            "code_sha256": document["code_sha256"],
        },
    )
    return document


def decode_oracle(
    probabilities: np.ndarray,
    *,
    foreground_threshold: float,
    boundary_threshold: float,
    marker_threshold: float,
    min_distance: int,
    center_weight: float,
    seam_weight: float,
) -> np.ndarray:
    foreground = probabilities[0] >= foreground_threshold
    mixed = (1.0 - seam_weight) * probabilities[1] + seam_weight * probabilities[4]
    marker_surface = (1.0 - center_weight) * probabilities[2] * (1.0 - mixed) + center_weight * probabilities[
        3
    ]
    marker_surface[~foreground] = 0.0
    marker_surface[mixed >= boundary_threshold] = 0.0
    coordinates = feature.peak_local_max(
        marker_surface,
        min_distance=min_distance,
        threshold_abs=marker_threshold,
        labels=foreground,
        exclude_border=False,
    )
    markers = np.zeros(foreground.shape, dtype=np.int32)
    for index, (y, x) in enumerate(coordinates, 1):
        markers[y, x] = index
    if not markers.max():
        return markers
    return segmentation.watershed(
        mixed - probabilities[2], markers=markers, mask=foreground, watershed_line=True
    ).astype(np.int32)


def _n1_probabilities(images: np.ndarray) -> tuple[np.ndarray, list[str]]:
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("mechanism oracle is CPU-only and refuses an initialized CUDA runtime")
    tensor = torch.from_numpy(images.astype(np.float32)[:, None] / 255.0)
    member_probabilities, hashes = [], []
    for seed in (20260725, 20260726, 20260727):
        path = ROOT / "models" / "lamellastar-v1" / "members" / f"seed-{seed}" / "weights.npz"
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        archive = np.load(path)
        model = build_model("lamellastar", 24)
        model.load_state_dict({name: torch.from_numpy(archive[name]) for name in archive.files})
        model.eval()
        batches = []
        with torch.inference_mode():
            for start in range(0, len(tensor), 8):
                batches.append(torch.sigmoid(model(tensor[start : start + 8])).numpy())
        member_probabilities.append(np.concatenate(batches))
    stacked = np.clip(np.stack(member_probabilities), 1e-6, 1 - 1e-6)
    logits = np.log(stacked / (1 - stacked)).mean(axis=0)
    return 1 / (1 + np.exp(-logits)), hashes


def _metric_rows(predictions: list[np.ndarray], split: dict) -> list[dict]:
    rows = []
    for index, prediction in enumerate(predictions):
        metrics = full_instance_metrics(
            prediction,
            split["labels"][index],
            boundary_tolerance_px=1e-9,
        )
        rows.append(
            {
                "sample_id": str(split["sample_ids"][index]),
                "group_id": str(split["group_ids"][index]),
                "condition_id": str(split["conditions"][index]),
                "appearance_index": 0,
                "failed": False,
                **metrics,
            }
        )
    return rows


def run(*, output: Path) -> dict:
    policy = StoragePolicy.production()
    output = policy.validate_output(output)
    sealed = verify_sealed_surface(output)
    if sealed["seal"]["state"] != "sealed-unspent":
        raise RuntimeError("mechanism oracle requires a sealed-unspent confirmation surface")
    if canonical_comparator_bindings() != sealed["seal"]["comparators"]:
        raise RuntimeError("comparator binding drifted after confirmation sealing")
    build_working_cache(output)
    working_manifest, cache = verify_working_cache(output)
    calibration = select_split(cache, "calibration")
    _, indices = np.unique(calibration["group_ids"], return_index=True)
    indices = np.sort(indices)
    representatives = {key: value[indices] for key, value in calibration.items()}
    probabilities, base_hashes = _n1_probabilities(representatives["images"])
    run_document = json.loads((ROOT / "models/lamellastar-v1/run.json").read_text(encoding="utf-8"))
    base_calibration = run_document["calibration"]
    baseline_predictions = [
        probabilities_to_instances(
            probability,
            **{
                key: base_calibration[key]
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
    baseline = aggregate_rows(_metric_rows(baseline_predictions, representatives), split="calibration")

    oracle_probabilities = np.concatenate(
        (
            probabilities,
            np.stack([exact_seam_target(labels) for labels in representatives["labels"]])[:, None],
        ),
        axis=1,
    )
    names = tuple(CALIBRATION_GRID)
    best = {"mean_ap": -1.0, "configuration": None, "predictions": None}
    for values in itertools.product(*(CALIBRATION_GRID[name] for name in names)):
        configuration = dict(zip(names, values, strict=True))
        predictions = [decode_oracle(probability, **configuration) for probability in oracle_probabilities]
        mean_ap = float(
            np.mean(
                [
                    mask_ap(prediction, truth)["ap"]
                    for prediction, truth in zip(predictions, representatives["labels"], strict=True)
                ]
            )
        )
        if mean_ap > best["mean_ap"]:
            best = {"mean_ap": mean_ap, "configuration": configuration, "predictions": predictions}
    oracle = aggregate_rows(_metric_rows(best["predictions"], representatives), split="calibration")
    verdict = mechanism_admission(baseline, oracle)
    import torch

    report = {
        "schema": "frothseg.lamella-refine-mechanism-oracle/v1",
        "surface": "calibration representatives only; confirmation archive remained encrypted and unopened",
        "confirmation_seal_sha256": hashlib.sha256(
            (output / "confirmation-g3.seal.json").read_bytes()
        ).hexdigest(),
        "cache": {
            "path": working_manifest["archive"]["path"],
            "sha256": working_manifest["archive"]["sha256"],
            "source_contract_sha256": SOURCE_CONTRACT_SHA256,
            "working_contract_sha256": working_manifest["working_contract_sha256"],
        },
        "base_member_hashes": base_hashes,
        "configuration": best["configuration"],
        "baseline": {key: value for key, value in baseline.items() if key != "rows"},
        "oracle": {key: value for key, value in oracle.items() if key != "rows"},
        "admission": verdict,
        "environment": {
            "python": platform.python_version(),
            "sys_executable": sys.executable,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_initialized": torch.cuda.is_initialized(),
            "launch_command": "python -m research.frontier.lamella_refine.oracle",
        },
    }
    if verdict["passed"]:
        return record_oracle_evidence(output, report)
    return _record_negative(output, report)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(output=args.output)
    print(json.dumps({"admission": report["admission"], "configuration": report["configuration"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
