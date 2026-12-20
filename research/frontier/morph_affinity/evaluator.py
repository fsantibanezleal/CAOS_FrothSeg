"""One-calibration, fresh-development, and confirmation execution for N7."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from research.frontier.affinity_graph.evaluator import _candidate_predictions as _n5_predictions
from research.frontier.affinity_graph.training import load_frozen_fields
from research.frontier.affinity_graph.working_data import verify_working_cache
from research.frontier.lamella_refine.evaluator import (
    _cellpose_loader,
    _cellpose_predictions,
    _fresh_n1_fields,
    _n1_predictions,
    _score_predictions,
)

from .admission import admission
from .protocol import (
    StoragePolicy,
    _names,
    _sha256,
    atomic_write_json,
    burn_surface,
    code_hashes,
    open_surface,
    record_calibration,
    record_development,
    read_calibration_outcome,
    verify_all_surfaces,
    verify_calibration,
    verify_surface,
)
from .selector import SelectorConfig, calibrate_selector, select_case

CONFIRMATION_RESULT = "confirmation-result.json"
CONFIRMATION_SEAL = "confirmation-result.seal.json"


def _surface(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    required = ("images", "labels", "sample_ids", "group_ids", "conditions", "appearance_indices")
    if any(name not in arrays for name in required):
        raise RuntimeError("evaluation surface is incomplete")
    count = len(arrays["images"])
    if any(len(arrays[name]) != count for name in required):
        raise RuntimeError("evaluation surface arrays have inconsistent lengths")
    return {name: np.asarray(arrays[name]) for name in required}


def _frozen_predictions(
    n5_output: Path,
    surface: Mapping[str, np.ndarray],
    base_logits: np.ndarray,
    *,
    base_errors: Sequence[BaseException | None] | None = None,
    cellpose_loader: Callable = _cellpose_loader,
) -> dict[str, list[np.ndarray | BaseException]]:
    import torch

    return {
        "n5": _n5_predictions(
            n5_output, surface["images"], base_logits, device=torch.device("cuda")
        ),
        "n1": _n1_predictions(base_logits, base_errors=base_errors),
        "cellpose_sam": _cellpose_predictions(surface["images"], loader=cellpose_loader),
    }


def _selected_predictions(
    arms: Mapping[str, Sequence[np.ndarray | BaseException]],
    *,
    config: SelectorConfig,
    calibration_median_d32: float,
) -> tuple[list[np.ndarray | BaseException], list[dict]]:
    selected, decisions = [], []
    for values in zip(arms["n5"], arms["n1"], arms["cellpose_sam"], strict=True):
        prediction, decision = select_case(
            n5=values[0],
            n1=values[1],
            cellpose_sam=values[2],
            config=config,
            calibration_median_d32=calibration_median_d32,
        )
        selected.append(prediction)
        decisions.append(decision)
    return selected, decisions


def run_calibration(
    output: Path,
    *,
    cellpose_loader: Callable = _cellpose_loader,
) -> dict:
    output = StoragePolicy.production().validate_output(output)
    if (output / "calibration-result.seal.json").is_file():
        return read_calibration_outcome(output)
    verify_all_surfaces(output)
    n5_output = output.parent / "n5-affinity-graph"
    cache_manifest, cache = verify_working_cache(n5_output)
    _, base_logits = load_frozen_fields(n5_output)
    indices = np.flatnonzero(cache["splits"] == "calibration")
    if len(indices) != 64:
        raise RuntimeError("N7 requires exactly 64 working calibration cases")
    surface = _surface({key: values[indices] for key, values in cache.items()})
    arms = _frozen_predictions(
        n5_output, surface, base_logits[indices], cellpose_loader=cellpose_loader
    )
    report = calibrate_selector(arms, surface, scorer=_score_predictions)
    report.update(
        surface="all 64 frozen working calibration cases",
        n5_candidate_identity_sha256=_sha256(n5_output / "candidate-identity.json"),
        working_surface={
            "sample_ids": [str(value) for value in surface["sample_ids"]],
            "split": "calibration",
            "cache_archive_sha256": cache_manifest["archive"]["sha256"],
            "working_contract_sha256": cache_manifest["working_contract_sha256"],
        },
    )
    return record_calibration(output, report)


def _evaluate_fresh(
    output: Path,
    surface: Mapping[str, np.ndarray],
    *,
    cellpose_loader: Callable,
) -> tuple[dict[str, list[dict]], list[dict]]:
    calibration = verify_calibration(output)
    selected = calibration.get("selected") or {}
    config = SelectorConfig.from_mapping(selected.get("configuration", {}))
    median = float(selected["calibration_median_d32"])
    n5_output = output.parent / "n5-affinity-graph"
    base_logits, base_errors = _fresh_n1_fields(surface["images"])
    arms = _frozen_predictions(
        n5_output,
        surface,
        base_logits,
        base_errors=base_errors,
        cellpose_loader=cellpose_loader,
    )
    candidate_predictions, decisions = _selected_predictions(
        arms, config=config, calibration_median_d32=median
    )
    scored = {
        "candidate": _score_predictions(candidate_predictions, surface),
        "n1": _score_predictions(arms["n1"], surface),
        "cellpose_sam": _score_predictions(arms["cellpose_sam"], surface),
    }
    return scored, decisions


def run_development(
    output: Path,
    *,
    identity: Path,
    cellpose_loader: Callable = _cellpose_loader,
    crypto=None,
) -> dict:
    output = StoragePolicy.production().validate_output(output)
    capability = burn_surface(output, "development", identity=identity, crypto=crypto)
    try:
        arrays = open_surface(
            output, "development", identity=identity, capability=capability, crypto=crypto
        )
        surface = _surface(arrays)
        arms, decisions = _evaluate_fresh(output, surface, cellpose_loader=cellpose_loader)
        verdict = admission(arms, split="fresh-development")
        document = {
            "schema": "frothseg.morph-affinity-development-result/v1",
            "surface": "all 256 generation-7 cases; permanently spent single-use access",
            "arms": arms,
            "selector_decisions": decisions,
            "admission": verdict,
            "access_sha256": _sha256(output / _names("development")["access"]),
        }
    except Exception as error:
        record_development(
            output,
            {
                "schema": "frothseg.morph-affinity-development-result/v1",
                "surface": "generation-7 access permanently spent",
                "admission": {"passed": False, "verdict": "infrastructure-no-verdict"},
                "infrastructure_failure": {"class": type(error).__name__, "message": str(error)},
            },
        )
        raise
    return record_development(output, document)


def _write_confirmation_once(output: Path, document: Mapping) -> dict:
    path, seal_path = output / CONFIRMATION_RESULT, output / CONFIRMATION_SEAL
    if seal_path.exists():
        if not path.is_file() or json.loads(seal_path.read_text()).get("report_sha256") != _sha256(path):
            raise RuntimeError("confirmation result seal is stale")
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("code_sha256") != code_hashes():
            raise RuntimeError("confirmation result code closure changed")
        if existing.get("admission", {}).get("passed"):
            if existing["admission"] != admission(existing.get("arms", {}), split="confirmation"):
                raise RuntimeError("stored confirmation admission recomputation failed")
            verified = verify_surface(output, "confirmation")
            names = _names("confirmation")
            access_path = output / names["access"]
            identity = existing.get("surface_identity") or {}
            if (
                not access_path.is_file()
                or identity.get("archive_sha256") != verified["seal"].get("archive_sha256")
                or identity.get("manifest_sha256") != verified["seal"].get("manifest_sha256")
                or identity.get("access_sha256") != _sha256(access_path)
            ):
                raise RuntimeError("stored confirmation is not bound to authenticated access")
        return existing
    if path.exists():
        raise RuntimeError("partial confirmation result already exists")
    verified = verify_surface(output, "confirmation")
    names = _names("confirmation")
    access_path = output / names["access"]
    surface_seal = verified["seal"]
    if (
        surface_seal.get("state") != "spent"
        or not surface_seal.get("access_claimed")
        or not access_path.is_file()
        or surface_seal.get("access_receipt_sha256") != _sha256(access_path)
    ):
        raise RuntimeError("confirmation result requires authenticated spent access")
    access = json.loads(access_path.read_text(encoding="utf-8"))
    if access.get("surface") != "confirmation" or access.get("state") != "claimed":
        raise RuntimeError("confirmation access receipt is invalid")
    payload = dict(document)
    if payload.get("schema") != "frothseg.morph-affinity-confirmation-result/v1":
        raise RuntimeError("confirmation result schema is invalid")
    no_verdict = payload.get("admission") == {
        "passed": False,
        "verdict": "infrastructure-no-verdict",
    }
    if not no_verdict:
        recomputed = admission(payload.get("arms", {}), split="confirmation")
        if payload.get("admission") != recomputed:
            raise RuntimeError("confirmation admission does not match recomputation")
        if payload.get("access_sha256") != _sha256(access_path):
            raise RuntimeError("confirmation result is not bound to its access receipt")
    payload.update(
        code_sha256=code_hashes(),
        surface_identity={
            "archive_sha256": surface_seal["archive_sha256"],
            "manifest_sha256": surface_seal["manifest_sha256"],
            "access_sha256": _sha256(access_path),
        },
    )
    atomic_write_json(path, payload)
    atomic_write_json(seal_path, {"report_sha256": _sha256(path)})
    return payload


def run_confirmation(
    output: Path,
    *,
    identity: Path,
    cellpose_loader: Callable = _cellpose_loader,
    crypto=None,
) -> dict:
    output = StoragePolicy.production().validate_output(output)
    if (output / CONFIRMATION_SEAL).exists():
        return _write_confirmation_once(output, {})
    capability = burn_surface(output, "confirmation", identity=identity, crypto=crypto)
    try:
        arrays = open_surface(
            output, "confirmation", identity=identity, capability=capability, crypto=crypto
        )
        surface = _surface(arrays)
        arms, decisions = _evaluate_fresh(output, surface, cellpose_loader=cellpose_loader)
        verdict = admission(arms, split="confirmation")
        document = {
            "schema": "frothseg.morph-affinity-confirmation-result/v1",
            "surface": "all 256 generation-8 cases; permanently spent single-use access",
            "arms": arms,
            "selector_decisions": decisions,
            "admission": verdict,
            "access_sha256": _sha256(output / _names("confirmation")["access"]),
        }
    except Exception as error:
        _write_confirmation_once(
            output,
            {
                "schema": "frothseg.morph-affinity-confirmation-result/v1",
                "surface": "generation-8 access permanently spent",
                "admission": {"passed": False, "verdict": "infrastructure-no-verdict"},
                "infrastructure_failure": {"class": type(error).__name__, "message": str(error)},
            },
        )
        raise
    return _write_confirmation_once(output, document)
