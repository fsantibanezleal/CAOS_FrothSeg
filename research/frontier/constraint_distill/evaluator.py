"""One-use fresh development and confirmation execution for ConstraintDistill."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from research.frontier.lamella_refine.evaluator import (
    _cellpose_loader,
    _fresh_n1_fields,
    _score_predictions,
)
from research.frontier.morph_affinity.evaluator import _frozen_predictions, _surface
from research.frontier.morph_affinity.selector import consensus_repair
from research.frontier.pareto_router.features import ARM_NAMES, FEATURE_NAMES, extract_features

from .admission import admission
from .protected_model import predict_members, select_predictions
from .protocol import (
    _names,
    _sha256,
    atomic_write_json,
    burn_surface,
    code_hashes,
    open_surface,
    verify_surface,
)


def _evaluate(
    output: Path, n8_output: Path, surface: Mapping[str, np.ndarray], *, cellpose_loader: Callable,
) -> tuple[dict, list[dict]]:
    n5_output = output.parent / "n5-affinity-graph"
    base_logits, base_errors = _fresh_n1_fields(surface["images"])
    frozen = _frozen_predictions(
        n5_output, surface, base_logits, base_errors=base_errors, cellpose_loader=cellpose_loader
    )
    morph = []
    for n5, cellpose in zip(frozen["n5"], frozen["cellpose_sam"], strict=True):
        if isinstance(n5, BaseException):
            morph.append(n5)
        elif isinstance(cellpose, BaseException):
            morph.append(cellpose)
        else:
            try:
                morph.append(consensus_repair(n5, cellpose, containment_threshold=0.9)[0])
            except (TypeError, ValueError, RuntimeError, FloatingPointError) as error:
                morph.append(error)
    arms = {"n1": frozen["n1"], "cellpose_sam": frozen["cellpose_sam"], "morph_affinity": morph}
    features, valid = [], []
    for index in range(len(surface["images"])):
        case = {name: arms[name][index] for name in ARM_NAMES}
        try:
            features.append(extract_features(surface["images"][index], case))
            valid.append(not any(isinstance(value, BaseException) for value in case.values()))
        except (TypeError, ValueError, RuntimeError, FloatingPointError):
            features.append(np.zeros(len(FEATURE_NAMES), np.float64))
            valid.append(False)
    outputs = predict_members(output, n8_output, np.asarray(features))
    selected, decisions = select_predictions(outputs, np.asarray(valid))
    candidate = [arms[ARM_NAMES[int(arm)]][index] for index, arm in enumerate(selected)]
    scored = {
        "candidate": _score_predictions(candidate, surface),
        "n1": _score_predictions(arms["n1"], surface),
        "cellpose_sam": _score_predictions(arms["cellpose_sam"], surface),
    }
    return scored, decisions


def _record_result(output: Path, n8_output: Path, surface: str, document: Mapping) -> dict:
    output = Path(output)
    name = f"{surface}-result.json"
    seal_name = f"{surface}-result.seal.json"
    path, seal_path = output / name, output / seal_name
    if seal_path.exists():
        if not path.is_file() or json.loads(seal_path.read_text(encoding="utf-8")).get("report_sha256") != _sha256(path):
            raise RuntimeError(f"N9 {surface} result seal is stale")
        return json.loads(path.read_text(encoding="utf-8"))
    verified = verify_surface(output, n8_output, surface)
    access = output / _names(surface)["access"]
    if verified["seal"].get("state") != "spent" or not verified["seal"].get("access_claimed") or not access.is_file():
        raise RuntimeError(f"N9 {surface} result requires authenticated spent access")
    payload = dict(document)
    payload.update(
        code_sha256=code_hashes(),
        surface_identity={
            "archive_sha256": verified["seal"]["archive_sha256"],
            "manifest_sha256": verified["seal"]["manifest_sha256"],
            "access_sha256": _sha256(access),
        },
    )
    if "infrastructure_failure" not in payload:
        expected = admission(payload.get("arms", {}), split="fresh-development" if surface == "development" else "confirmation")
        if payload.get("admission") != expected:
            raise RuntimeError(f"N9 {surface} admission differs from recomputation")
    atomic_write_json(path, payload)
    atomic_write_json(seal_path, {"report_sha256": _sha256(path)})
    return payload


def run_surface(
    output: Path, n8_output: Path, surface_name: str, *, identity: Path,
    cellpose_loader: Callable = _cellpose_loader, crypto=None,
) -> dict:
    output = Path(output)
    if surface_name not in {"development", "confirmation"}:
        raise ValueError("surface must be development or confirmation")
    capability = burn_surface(output, n8_output, surface_name, identity=identity, crypto=crypto)
    try:
        arrays = open_surface(
            output, n8_output, surface_name, identity=identity, capability=capability, crypto=crypto
        )
        surface = _surface(arrays)
        arms, decisions = _evaluate(output, n8_output, surface, cellpose_loader=cellpose_loader)
        split = "fresh-development" if surface_name == "development" else "confirmation"
        verdict = admission(arms, split=split)
        document = {
            "schema": f"frothseg.constraint-distill-{surface_name}-result/v1",
            "surface": f"all 256 generation-{11 if surface_name == 'development' else 12} cases; permanently spent single-use access",
            "arms": arms, "selector_decisions": decisions, "admission": verdict,
            "access_sha256": _sha256(output / _names(surface_name)["access"]),
        }
    except Exception as error:
        _record_result(
            output, n8_output, surface_name,
            {"schema": f"frothseg.constraint-distill-{surface_name}-result/v1",
             "surface": f"generation-{11 if surface_name == 'development' else 12} access permanently spent",
             "admission": {"passed": False, "verdict": "infrastructure-no-verdict"},
             "infrastructure_failure": {"class": type(error).__name__, "message": str(error)}},
        )
        raise
    return _record_result(output, n8_output, surface_name, document)

