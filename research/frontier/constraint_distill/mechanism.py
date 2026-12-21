"""Authenticated working-data mechanism gate for ConstraintDistill."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from research.frontier.lamella_refine.admission import aggregate_rows
from research.frontier.morph_affinity.selector import _calibration_clauses
from research.frontier.pareto_router.features import ARM_NAMES, FEATURE_NAMES, extract_features
from research.frontier.pareto_router.router import group_folds
from research.frontier.pareto_router.working import decode_arms, verify_working_arms

from .distiller import DistillerConfig, choose_arm, cross_fit_distiller

RESULT_NAME = "mechanism-result.json"
SEAL_NAME = "mechanism-result.seal.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _code_hashes() -> dict[str, str]:
    here = Path(__file__).resolve()
    paths = {
        "distiller.py": here.with_name("distiller.py"),
        "mechanism.py": here,
        "experiment.py": here.with_name("experiment.py"),
        "PREREGISTRATION.md": here.with_name("PREREGISTRATION.md"),
        "pareto_router/features.py": here.parents[1] / "pareto_router" / "features.py",
        "pareto_router/working.py": here.parents[1] / "pareto_router" / "working.py",
        "morph_affinity/selector.py": here.parents[1] / "morph_affinity" / "selector.py",
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _working_identity(n8_output: Path) -> dict:
    manifest, _ = verify_working_arms(n8_output)
    return {
        "n8_output": str(n8_output.resolve()),
        "manifest_sha256": _sha256(n8_output / "working-arms-v1.json"),
        "archive_sha256": _sha256(n8_output / "working-arms-v1.npz"),
        "seal_sha256": _sha256(n8_output / "working-arms-v1.seal.json"),
        "source_cache_sha256": manifest["source_cache_sha256"],
        "working_contract_sha256": manifest["working_contract_sha256"],
    }


def evaluate_mechanism(n8_output: Path, *, config: DistillerConfig = DistillerConfig()) -> dict:
    _, arrays = verify_working_arms(n8_output)
    arms = decode_arms(arrays)
    n8_report = json.loads((n8_output / "mechanism-result.json").read_text(encoding="utf-8"))
    arm_rows = n8_report.get("arm_rows") or {}
    if set(arm_rows) != set(ARM_NAMES) or any(len(arm_rows[name]) != 320 for name in ARM_NAMES):
        raise RuntimeError("N9 requires the complete authenticated frozen-arm row matrix")
    features, valid = [], []
    for index in range(320):
        case = {name: arms[name][index] for name in ARM_NAMES}
        features.append(extract_features(arrays["images"][index], case))
        valid.append(not any(isinstance(value, BaseException) for value in case.values()))
    crossfit = cross_fit_distiller(
        np.asarray(features),
        arm_rows,
        [str(value) for value in arrays["group_ids"]],
        [str(value) for value in arrays["conditions"]],
        feature_valid=valid,
        config=config,
    )
    candidate_rows = [
        arm_rows[ARM_NAMES[int(arm)]][index]
        for index, arm in enumerate(crossfit["selected_arm_indices"])
    ]
    summaries = {
        name: aggregate_rows(rows, split="working-crossfit")
        for name, rows in {**arm_rows, "candidate": candidate_rows}.items()
    }
    for summary in summaries.values():
        summary.pop("rows")
    clauses = _calibration_clauses(summaries["candidate"], summaries["n1"], summaries["cellpose_sam"])
    return {
        "schema": "frothseg.constraint-distill-mechanism/v1",
        "candidate": "ConstraintDistill",
        "surface": "all 320 working cases with group-out-of-fold constraint distillation",
        "passed": all(clauses.values()),
        "clauses": clauses,
        "summaries": summaries,
        "arm_allocation": {
            name: int(np.sum(crossfit["selected_arm_indices"] == index))
            for index, name in enumerate(ARM_NAMES)
        },
        "feature_schema": list(FEATURE_NAMES),
        "distiller_config": crossfit["config"],
        "fold_audit": crossfit["fold_audit"],
        "fold_assignments": crossfit["fold_assignments"].tolist(),
        "member_outputs": crossfit["member_outputs"].tolist(),
        "decisions": crossfit["decisions"],
        "candidate_rows": candidate_rows,
        "arm_rows": arm_rows,
        "protected_surface_created": False,
        "test_or_reserve_read": False,
    }


def _validate_report(report: Mapping, *, n8_output: Path | None) -> dict:
    required = {
        "schema", "candidate", "surface", "passed", "clauses", "summaries",
        "arm_allocation", "feature_schema", "distiller_config", "fold_audit",
        "fold_assignments", "member_outputs", "decisions", "candidate_rows",
        "arm_rows", "protected_surface_created", "test_or_reserve_read",
        "code_sha256", "working_identity",
    }
    if set(report) != required:
        raise RuntimeError("N9 mechanism report field set differs from the frozen contract")
    if report.get("schema") != "frothseg.constraint-distill-mechanism/v1" or report.get("candidate") != "ConstraintDistill":
        raise RuntimeError("N9 mechanism identity differs from the frozen contract")
    if report.get("feature_schema") != list(FEATURE_NAMES) or report.get("distiller_config") != DistillerConfig().as_dict():
        raise RuntimeError("N9 feature or configuration contract changed")
    if report.get("code_sha256") != _code_hashes():
        raise RuntimeError("N9 mechanism code closure changed")
    arm_rows = report.get("arm_rows") or {}
    candidate_rows = report.get("candidate_rows") or []
    if set(arm_rows) != set(ARM_NAMES) or len(candidate_rows) != 320 or any(len(arm_rows[name]) != 320 for name in ARM_NAMES):
        raise RuntimeError("N9 retained row evidence is incomplete")
    summaries = {
        name: aggregate_rows(rows, split="working-crossfit")
        for name, rows in {**arm_rows, "candidate": candidate_rows}.items()
    }
    for summary in summaries.values():
        summary.pop("rows")
    clauses = _calibration_clauses(summaries["candidate"], summaries["n1"], summaries["cellpose_sam"])
    if report.get("summaries") != summaries or report.get("clauses") != clauses or report.get("passed") != all(clauses.values()):
        raise RuntimeError("N9 mechanism verdict differs from retained rows")
    outputs = np.asarray(report.get("member_outputs"), np.float64)
    assignments = np.asarray(report.get("fold_assignments"), np.int16)
    decisions = report.get("decisions") or []
    if outputs.shape != (320, 3, 2) or assignments.shape != (320,) or len(decisions) != 320 or not np.isfinite(outputs).all():
        raise RuntimeError("N9 member or fold evidence is incomplete")
    for index in range(320):
        selected, decision = choose_arm(
            outputs[index],
            feature_valid=not any(bool(arm_rows[name][index].get("failed")) for name in ARM_NAMES),
        )
        if decisions[index] != decision or candidate_rows[index] != arm_rows[ARM_NAMES[selected]][index]:
            raise RuntimeError("N9 decision differs from retained member outputs")
    allocation = {name: sum(row.get("arm") == name for row in decisions) for name in ARM_NAMES}
    if report.get("arm_allocation") != allocation:
        raise RuntimeError("N9 arm allocation differs from retained decisions")
    groups = [str(row["group_id"]) for row in arm_rows["n1"]]
    expected_assignments = group_folds(groups, DistillerConfig().folds)
    if not np.array_equal(assignments, expected_assignments):
        raise RuntimeError("N9 fold assignments differ from the frozen group rule")
    audits = report.get("fold_audit") or []
    group_array = np.asarray(groups)
    if len(audits) != DistillerConfig().folds:
        raise RuntimeError("N9 fold audit is incomplete")
    for fold, audit in enumerate(audits):
        evaluation = expected_assignments == fold
        expected_training = sorted(set(group_array[~evaluation].tolist()))
        expected_evaluation = sorted(set(group_array[evaluation].tolist()))
        allocation = audit.get("oracle_allocation") or []
        if (
            audit.get("fold") != fold
            or audit.get("training_groups") != expected_training
            or audit.get("evaluation_groups") != expected_evaluation
            or audit.get("overlap") != []
            or len(allocation) != len(ARM_NAMES)
            or sum(int(value) for value in allocation) != int(np.sum(~evaluation))
        ):
            raise RuntimeError("N9 fold audit differs from the retained group evidence")
    if n8_output is None:
        if report.get("working_identity") != {"mode": "test-only"}:
            raise RuntimeError("N9 test report has an invalid working identity")
    elif report.get("working_identity") != _working_identity(n8_output):
        raise RuntimeError("N9 report differs from the authenticated working cache")
    if report.get("protected_surface_created") is not False or report.get("test_or_reserve_read") is not False:
        raise RuntimeError("N9 mechanism crossed the protected research boundary")
    return dict(report)


def record_result(output: Path, n8_output: Path, report: Mapping, *, test_only: bool = False) -> dict:
    output = Path(output).resolve()
    if test_only:
        if "PYTEST_CURRENT_TEST" not in os.environ:
            raise RuntimeError("N9 test-only writing is pytest-only")
    else:
        root = os.environ.get("CAOS_TRAINING_ROOT")
        if not root or output != (Path(root).resolve() / "n9-constraint-distill"):
            raise RuntimeError("N9 output must live at $CAOS_TRAINING_ROOT/n9-constraint-distill")
    output.mkdir(parents=True, exist_ok=True)
    result_path, seal_path = output / RESULT_NAME, output / SEAL_NAME
    if result_path.exists() or seal_path.exists():
        return verify_result(output, n8_output)
    payload = {
        **dict(report),
        "code_sha256": _code_hashes(),
        "working_identity": {"mode": "test-only"} if test_only else _working_identity(n8_output),
    }
    _validate_report(payload, n8_output=None if test_only else n8_output)
    _atomic_json(result_path, payload)
    _atomic_json(seal_path, {"report_sha256": _sha256(result_path)})
    return payload


def verify_result(output: Path, n8_output: Path) -> dict:
    result_path, seal_path = Path(output) / RESULT_NAME, Path(output) / SEAL_NAME
    if not result_path.is_file() or not seal_path.is_file():
        raise RuntimeError("N9 mechanism result or seal is missing")
    if json.loads(seal_path.read_text(encoding="utf-8")).get("report_sha256") != _sha256(result_path):
        raise RuntimeError("N9 mechanism result digest mismatch")
    report = json.loads(result_path.read_text(encoding="utf-8"))
    test_only = report.get("working_identity") == {"mode": "test-only"}
    if test_only and "PYTEST_CURRENT_TEST" not in os.environ:
        raise RuntimeError("N9 test evidence is forbidden outside pytest")
    return _validate_report(report, n8_output=None if test_only else n8_output)


def authorize_protected_design(output: Path, n8_output: Path) -> dict:
    report = verify_result(output, n8_output)
    if not report.get("passed"):
        raise RuntimeError("N9 protected design is prohibited until the mechanism gate passes")
    return report


def run_from_cache(output: Path, n8_output: Path) -> dict:
    return record_result(output, n8_output, evaluate_mechanism(n8_output))

