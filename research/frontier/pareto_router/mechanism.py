"""Group-cross-fitted N8 mechanism gate and authenticated result handling."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from research.frontier.lamella_refine.admission import aggregate_rows
from research.frontier.lamella_refine.evaluator import _score_predictions
from research.frontier.morph_affinity.selector import _calibration_clauses

from .features import ARM_NAMES, FEATURE_NAMES, extract_features
from .router import TARGET_NAMES, RouterConfig, cross_fit_router, group_folds, select_arm
from .working import (
    ARCHIVE_NAME as WORKING_ARCHIVE,
    MANIFEST_NAME as WORKING_MANIFEST,
    SEAL_NAME as WORKING_SEAL,
    decode_arms,
    verify_working_arms,
)

RESULT_NAME = "mechanism-result.json"
SEAL_NAME = "mechanism-result.seal.json"


def _code_hashes() -> dict[str, str]:
    here = Path(__file__).resolve()
    root = here.parents[3]
    paths = {
        "features.py": here.with_name("features.py"),
        "router.py": here.with_name("router.py"),
        "working.py": here.with_name("working.py"),
        "mechanism.py": here,
        "experiment.py": here.with_name("experiment.py"),
        "PREREGISTRATION.md": here.with_name("PREREGISTRATION.md"),
        "morph_affinity/selector.py": here.parents[1] / "morph_affinity" / "selector.py",
        "morph_affinity/evaluator.py": here.parents[1] / "morph_affinity" / "evaluator.py",
        "lamella_refine/admission.py": here.parents[1] / "lamella_refine" / "admission.py",
        "lamella_refine/evaluator.py": here.parents[1] / "lamella_refine" / "evaluator.py",
        "affinity_graph/working_data.py": here.parents[1] / "affinity_graph" / "working_data.py",
        "affinity_graph/training.py": here.parents[1] / "affinity_graph" / "training.py",
        "segment.py": root / "data-pipeline" / "fslab" / "science" / "segment.py",
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _json_digest(value: Mapping) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _working_identity(output: Path) -> dict:
    manifest, _ = verify_working_arms(output)
    return {
        "mode": "production",
        "manifest_sha256": _sha256(output / WORKING_MANIFEST),
        "archive_sha256": _sha256(output / WORKING_ARCHIVE),
        "seal_sha256": _sha256(output / WORKING_SEAL),
        "source_cache_sha256": manifest["source_cache_sha256"],
        "working_contract_sha256": manifest["working_contract_sha256"],
        "bindings_sha256": _json_digest(manifest["bindings"]),
    }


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


def _target_tensor(scored: Mapping[str, Sequence[Mapping]]) -> np.ndarray:
    rows = []
    for index in range(len(scored[ARM_NAMES[0]])):
        arm_rows = []
        for arm in ARM_NAMES:
            row = scored[arm][index]
            arm_rows.append(
                (
                    float(row["ap"]),
                    float(row["boundary_fscore"]),
                    float(row["d32_relative_error"]),
                    float(row["bsd_wasserstein"]),
                    float(row["merges"]),
                    float(row["splits"]),
                )
            )
        rows.append(arm_rows)
    tensor = np.asarray(rows, np.float64)
    if tensor.shape[1:] != (len(ARM_NAMES), len(TARGET_NAMES)) or not np.isfinite(tensor).all():
        raise RuntimeError("scored arms do not satisfy the finite target contract")
    return tensor


def evaluate_mechanism(
    surface: Mapping[str, np.ndarray],
    arms: Mapping[str, Sequence[np.ndarray | BaseException]],
    *,
    config: RouterConfig | None = None,
) -> dict:
    """Evaluate only on working data with group-out-of-fold decisions."""

    config = config or RouterConfig()
    required = ("images", "labels", "sample_ids", "group_ids", "conditions", "appearance_indices")
    if any(name not in surface for name in required) or set(arms) != set(ARM_NAMES):
        raise ValueError("surface or arm set is incomplete")
    count = len(surface["images"])
    if count != 320 or any(len(surface[name]) != count for name in required):
        raise ValueError("N8 mechanism gate requires all 320 working cases")
    features, valid = [], []
    for index in range(count):
        case = {name: arms[name][index] for name in ARM_NAMES}
        features.append(extract_features(surface["images"][index], case))
        valid.append(not any(isinstance(value, BaseException) for value in case.values()))
    scored = {name: _score_predictions(arms[name], surface) for name in ARM_NAMES}
    targets = _target_tensor(scored)
    crossfit = cross_fit_router(
        np.asarray(features),
        targets,
        [str(value) for value in surface["group_ids"]],
        feature_valid=valid,
        config=config,
    )
    selected_predictions = [
        arms[ARM_NAMES[int(arm)]][index]
        for index, arm in enumerate(crossfit["selected_arm_indices"])
    ]
    candidate_rows = _score_predictions(selected_predictions, surface)
    summaries = {
        name: aggregate_rows(rows, split="working-crossfit")
        for name, rows in {**scored, "candidate": candidate_rows}.items()
    }
    for summary in summaries.values():
        summary.pop("rows")
    clauses = _calibration_clauses(
        summaries["candidate"], summaries["n1"], summaries["cellpose_sam"]
    )
    allocation = {
        name: int(np.sum(crossfit["selected_arm_indices"] == index))
        for index, name in enumerate(ARM_NAMES)
    }
    return {
        "schema": "frothseg.pareto-router-mechanism/v1",
        "candidate": "ParetoRouter",
        "surface": "all 320 working cases with group-out-of-fold routing",
        "passed": all(clauses.values()),
        "clauses": clauses,
        "summaries": summaries,
        "arm_allocation": allocation,
        "feature_schema": list(FEATURE_NAMES),
        "router_config": crossfit["config"],
        "fold_audit": crossfit["fold_audit"],
        "fold_assignments": crossfit["fold_assignments"].tolist(),
        "member_predictions": crossfit["member_predictions"].tolist(),
        "decisions": crossfit["decisions"],
        "candidate_rows": candidate_rows,
        "arm_rows": scored,
        "protected_surface_created": False,
        "test_or_reserve_read": False,
    }


def _validate_report(report: Mapping, *, output: Path | None = None) -> dict:
    required = {
        "schema",
        "candidate",
        "surface",
        "passed",
        "clauses",
        "summaries",
        "arm_allocation",
        "feature_schema",
        "router_config",
        "fold_audit",
        "fold_assignments",
        "member_predictions",
        "decisions",
        "candidate_rows",
        "arm_rows",
        "protected_surface_created",
        "test_or_reserve_read",
        "code_sha256",
        "working_identity",
    }
    if set(report) != required:
        raise RuntimeError("mechanism report field set differs from the frozen contract")
    if report.get("schema") != "frothseg.pareto-router-mechanism/v1" or report.get("candidate") != "ParetoRouter":
        raise RuntimeError("mechanism report identity differs from the frozen contract")
    if report.get("feature_schema") != list(FEATURE_NAMES):
        raise RuntimeError("mechanism report feature schema differs from the frozen contract")
    if report.get("code_sha256") != _code_hashes():
        raise RuntimeError("mechanism report code closure differs from the frozen contract")
    config = report.get("router_config") or {}
    frozen = RouterConfig()
    expected_config = {
        "hidden_width": frozen.hidden_width,
        "epochs": frozen.epochs,
        "learning_rate": frozen.learning_rate,
        "weight_decay": frozen.weight_decay,
        "folds": frozen.folds,
        "seeds": list(frozen.seeds),
    }
    if config != expected_config:
        raise RuntimeError("mechanism report router configuration differs from the preregistration")
    arm_rows = report.get("arm_rows") or {}
    candidate_rows = report.get("candidate_rows") or []
    if set(arm_rows) != set(ARM_NAMES) or len(candidate_rows) != 320:
        raise RuntimeError("mechanism report does not retain all scored rows")
    if any(len(arm_rows[name]) != 320 for name in ARM_NAMES):
        raise RuntimeError("mechanism report arm evidence is incomplete")
    recomputed = {
        name: aggregate_rows(rows, split="working-crossfit")
        for name, rows in {**arm_rows, "candidate": candidate_rows}.items()
    }
    for summary in recomputed.values():
        summary.pop("rows")
    if report.get("summaries") != recomputed:
        raise RuntimeError("mechanism summaries differ from the retained scored rows")
    clauses = _calibration_clauses(
        recomputed["candidate"], recomputed["n1"], recomputed["cellpose_sam"]
    )
    if report.get("clauses") != clauses or report.get("passed") != all(clauses.values()):
        raise RuntimeError("mechanism verdict differs from recomputed clauses")
    decisions = report.get("decisions") or []
    allocation = report.get("arm_allocation") or {}
    if (
        len(decisions) != 320
        or set(allocation) != set(ARM_NAMES)
        or sum(int(value) for value in allocation.values()) != 320
    ):
        raise RuntimeError("mechanism decisions or arm allocation are incomplete")
    observed = {name: sum(row.get("arm") == name for row in decisions) for name in ARM_NAMES}
    if allocation != observed:
        raise RuntimeError("mechanism arm allocation differs from retained decisions")
    for index, decision in enumerate(decisions):
        arm = decision.get("arm")
        if arm not in ARM_NAMES or candidate_rows[index] != arm_rows[arm][index]:
            raise RuntimeError("mechanism candidate row differs from its retained arm decision")
    member_predictions = np.asarray(report.get("member_predictions"), np.float64)
    expected_prediction_shape = (320, 3, len(ARM_NAMES), len(TARGET_NAMES))
    assignments = np.asarray(report.get("fold_assignments"), np.int16)
    if member_predictions.shape != expected_prediction_shape or not np.isfinite(member_predictions).all():
        raise RuntimeError("mechanism member predictions are incomplete or non-finite")
    if assignments.shape != (320,):
        raise RuntimeError("mechanism fold assignments are incomplete")
    for index in range(320):
        selected, evidence = select_arm(
            member_predictions[index],
            feature_valid=not any(
                bool(arm_rows[name][index].get("failed")) for name in ARM_NAMES
            ),
        )
        if decisions[index] != evidence or ARM_NAMES[selected] != decisions[index].get("arm"):
            raise RuntimeError("mechanism decision differs from retained member predictions")
    audits = report.get("fold_audit") or []
    expected_folds = int((report.get("router_config") or {}).get("folds", 0))
    if len(audits) != expected_folds:
        raise RuntimeError("mechanism fold audit is incomplete")
    for row in audits:
        training = set(row.get("training_groups") or [])
        evaluation = set(row.get("evaluation_groups") or [])
        if row.get("overlap") != [] or training & evaluation or not training or not evaluation:
            raise RuntimeError("mechanism fold audit discloses group leakage")
    groups = [str(row["group_id"]) for row in arm_rows["n1"]]
    expected_assignments = group_folds(groups, expected_folds)
    if not np.array_equal(assignments, expected_assignments):
        raise RuntimeError("mechanism fold assignments differ from the frozen group rule")
    expected_audits = []
    groups_array = np.asarray(groups)
    for fold in range(expected_folds):
        evaluation = assignments == fold
        expected_audits.append(
            {
                "fold": fold,
                "training_groups": sorted(set(groups_array[~evaluation].tolist())),
                "evaluation_groups": sorted(set(groups_array[evaluation].tolist())),
                "overlap": [],
            }
        )
    if audits != expected_audits:
        raise RuntimeError("mechanism fold audit differs from the retained case groups")
    identity = report.get("working_identity") or {}
    if output is not None:
        if identity != _working_identity(output):
            raise RuntimeError("mechanism result differs from the authenticated working cache")
    elif identity != {"mode": "test-only"}:
        raise RuntimeError("mechanism result lacks an authenticated working-cache identity")
    if report.get("protected_surface_created") is not False or report.get("test_or_reserve_read") is not False:
        raise RuntimeError("mechanism result crossed the protected research boundary")
    return dict(report)


def record_mechanism_result(output: Path, report: Mapping, *, test_only: bool = False) -> dict:
    output = Path(output).resolve()
    if test_only:
        if "PYTEST_CURRENT_TEST" not in os.environ:
            raise RuntimeError("test-only result writing is available only under pytest")
    else:
        training = os.environ.get("CAOS_TRAINING_ROOT")
        expected = (Path(training).resolve() / "n8-pareto-router") if training else None
        if expected is None or output != expected:
            raise RuntimeError("N8 result must live at $CAOS_TRAINING_ROOT/n8-pareto-router")
    output.mkdir(parents=True, exist_ok=True)
    result_path, seal_path = output / RESULT_NAME, output / SEAL_NAME
    if result_path.exists() or seal_path.exists():
        return verify_mechanism_result(output)
    payload = {
        **dict(report),
        "code_sha256": _code_hashes(),
        "working_identity": {"mode": "test-only"} if test_only else _working_identity(output),
    }
    _validate_report(payload, output=None if test_only else output)
    _atomic_json(result_path, payload)
    _atomic_json(seal_path, {"report_sha256": _sha256(result_path)})
    return payload


def verify_mechanism_result(output: Path) -> dict:
    output = Path(output)
    result_path, seal_path = output / RESULT_NAME, output / SEAL_NAME
    if not result_path.is_file() or not seal_path.is_file():
        raise RuntimeError("N8 mechanism result or seal is missing")
    report = json.loads(result_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("report_sha256") != _sha256(result_path):
        raise RuntimeError("N8 mechanism result digest mismatch")
    test_identity = report.get("working_identity") == {"mode": "test-only"}
    if test_identity and "PYTEST_CURRENT_TEST" not in os.environ:
        raise RuntimeError("test-only mechanism evidence is forbidden outside pytest")
    return _validate_report(report, output=None if test_identity else output)


def authorize_protected_evaluation(output: Path) -> dict:
    report = verify_mechanism_result(output)
    if not report.get("passed"):
        raise RuntimeError("N8 protected evaluation is prohibited until the cross-fitted mechanism gate passes")
    return report


def run_from_cache(output: Path, *, config: RouterConfig | None = None) -> dict:
    _, arrays = verify_working_arms(output)
    surface = {
        name: arrays[name]
        for name in ("images", "labels", "sample_ids", "group_ids", "conditions", "appearance_indices")
    }
    report = evaluate_mechanism(surface, decode_arms(arrays), config=config)
    return record_mechanism_result(output, report)
