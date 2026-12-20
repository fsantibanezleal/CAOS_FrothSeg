"""Identical-surface N5 development and single-use confirmation evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from research.frontier.lamella_refine.evaluator import (
    _cellpose_loader,
    _cellpose_predictions,
    _fresh_n1_fields,
    _n1_predictions,
    _score_predictions,
)

from .admission import admission
from .model import SEEDS, decode_instances
from .protocol import (
    StoragePolicy,
    _sha256,
    atomic_write_json,
    burn_confirmation,
    open_confirmation,
    record_development,
    verify_sealed_surface,
)
from .training import load_frozen_fields, load_member, predict_fields
from .working_data import verify_working_cache

DEVELOPMENT_RESULT = "development-result.json"
CONFIRMATION_RESULT = "confirmation-result.json"


def _candidate_identity(output: Path) -> dict:
    identity_path = output / "candidate-identity.json"
    report_path = output / "training-run.json"
    seal_path = output / "training-run.seal.json"
    if not all(path.is_file() for path in (identity_path, report_path, seal_path)):
        raise RuntimeError("complete trained N5 identity is required")
    identity = json.loads(identity_path.read_text())
    report = json.loads(report_path.read_text())
    seal = json.loads(seal_path.read_text())
    if report.get("state") != "trained":
        raise RuntimeError("N5 training did not produce an admitted candidate identity")
    if seal.get("report_sha256") != _sha256(report_path):
        raise RuntimeError("N5 training report is stale or tampered")
    if report.get("candidate_identity_sha256") != _sha256(identity_path):
        raise RuntimeError("N5 candidate identity is stale or tampered")
    return identity


def _candidate_predictions(output: Path, images: np.ndarray, base_logits: np.ndarray, *, device) -> list:
    identity = _candidate_identity(output)
    configuration = identity.get("calibration")
    models = [load_member(output, seed, device=device) for seed in SEEDS]
    member_fields = [
        predict_fields(model, images, base_logits, device=device) for model in models
    ]
    fields = np.mean(np.stack(member_fields), axis=0)
    predictions = []
    for item in fields:
        try:
            predictions.append(decode_instances(item, **configuration))
        except Exception as error:
            predictions.append(error)
    return predictions


def _surface(arrays: Mapping[str, np.ndarray]) -> dict:
    required = ("images", "labels", "sample_ids", "group_ids", "conditions", "appearance_indices")
    if any(name not in arrays for name in required):
        raise RuntimeError("evaluation surface is incomplete")
    return {name: arrays[name] for name in required}


def _evaluate(output: Path, surface: Mapping[str, np.ndarray], base_logits: np.ndarray, *, cellpose_loader: Callable) -> dict:
    import torch

    candidate = _score_predictions(
        _candidate_predictions(output, surface["images"], base_logits, device=torch.device("cuda")),
        surface,
    )
    n1 = _score_predictions(_n1_predictions(base_logits), surface)
    cellpose = _score_predictions(
        _cellpose_predictions(surface["images"], loader=cellpose_loader), surface
    )
    return {"candidate": candidate, "n1": n1, "cellpose_sam": cellpose}


def _write_once(output: Path, name: str, document: Mapping) -> dict:
    path = output / name
    seal = output / f"{name}.seal.json"
    if seal.exists():
        existing = json.loads(path.read_text())
        if json.loads(seal.read_text()).get("report_sha256") != _sha256(path):
            raise RuntimeError(f"{name} seal is stale")
        return existing
    if path.exists():
        raise RuntimeError(f"partial {name} already exists")
    atomic_write_json(path, document)
    atomic_write_json(
        seal,
        {
            "schema": "frothseg.affinity-graph-result-seal/v1",
            "report_sha256": _sha256(path),
        },
    )
    return dict(document)


def run_development(output: Path, *, cellpose_loader: Callable = _cellpose_loader) -> dict:
    output = StoragePolicy.production().validate_output(output)
    verify_sealed_surface(output)
    _candidate_identity(output)
    _, cache = verify_working_cache(output)
    _, base_logits = load_frozen_fields(output)
    selector = cache["splits"] == "validation"
    surface = _surface({key: values[selector] for key, values in cache.items()})
    arms = _evaluate(output, surface, base_logits[selector], cellpose_loader=cellpose_loader)
    verdict = admission(arms, split="validation")
    document = {
        "schema": "frothseg.affinity-graph-development-result/v1",
        "surface": "all 64 frozen validation cases",
        "arms": arms,
        "admission": verdict,
        "candidate_identity_sha256": _sha256(output / "candidate-identity.json"),
    }
    result = _write_once(output, DEVELOPMENT_RESULT, document)
    if verdict["passed"]:
        record_development(output, result)
    return result


def run_confirmation(
    output: Path,
    *,
    identity: Path,
    cellpose_loader: Callable = _cellpose_loader,
    crypto=None,
) -> dict:
    output = StoragePolicy.production().validate_output(output)
    if (output / CONFIRMATION_RESULT).exists():
        return _write_once(output, CONFIRMATION_RESULT, {})
    capability = burn_confirmation(output, identity=identity, crypto=crypto)
    arrays = open_confirmation(output, identity=identity, capability=capability, crypto=crypto)
    surface = _surface(arrays)
    base_logits, base_errors = _fresh_n1_fields(surface["images"])
    import torch

    candidate = _score_predictions(
        _candidate_predictions(
            output, surface["images"], base_logits, device=torch.device("cuda")
        ),
        surface,
    )
    n1 = _score_predictions(_n1_predictions(base_logits, base_errors=base_errors), surface)
    cellpose = _score_predictions(
        _cellpose_predictions(surface["images"], loader=cellpose_loader), surface
    )
    arms = {"candidate": candidate, "n1": n1, "cellpose_sam": cellpose}
    verdict = admission(arms, split="confirmation")
    return _write_once(
        output,
        CONFIRMATION_RESULT,
        {
            "schema": "frothseg.affinity-graph-confirmation-result/v1",
            "surface": "all 256 generation-5 cases; single-use spent access",
            "arms": arms,
            "admission": verdict,
            "candidate_identity_sha256": _sha256(output / "candidate-identity.json"),
            "confirmation_access_sha256": _sha256(output / "confirmation-g5.access.json"),
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("development", "confirmation"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity", type=Path)
    args = parser.parse_args()
    if args.mode == "development":
        report = run_development(args.output)
    else:
        if args.identity is None:
            parser.error("--identity is required for confirmation")
        report = run_confirmation(args.output, identity=args.identity)
    print(json.dumps(report["admission"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
