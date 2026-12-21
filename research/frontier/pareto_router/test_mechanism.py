from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from research.frontier.lamella_refine.admission import aggregate_rows
from research.frontier.morph_affinity.selector import _calibration_clauses

from .features import ARM_NAMES, FEATURE_NAMES
from .mechanism import (
    authorize_protected_evaluation,
    evaluate_mechanism,
    record_mechanism_result,
    verify_mechanism_result,
)
from .router import RouterConfig
from .router import group_folds, select_arm


def _surface() -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray | BaseException]]]:
    count = 320
    images = np.zeros((count, 12, 12), dtype=np.uint8)
    labels = np.zeros((count, 12, 12), dtype=np.int32)
    arms = {name: [] for name in ARM_NAMES}
    for index in range(count):
        images[index] = (np.arange(144).reshape(12, 12) + index) % 255
        labels[index, 2:7, 2:7] = 1
        labels[index, 7:10, 7:10] = 2
        for name in ARM_NAMES:
            arms[name].append(labels[index].copy())
    arms["cellpose_sam"][3] = RuntimeError("retained frozen-arm failure")
    conditions = np.asarray(
        ["fine-froth" if index % 2 == 0 else "coarse-froth" for index in range(count)]
    )
    surface = {
        "images": images,
        "labels": labels,
        "sample_ids": np.asarray([f"sample-{index}" for index in range(count)]),
        "group_ids": np.asarray([f"group-{index // 2}" for index in range(count)]),
        "conditions": conditions,
        "appearance_indices": np.asarray([index % 2 for index in range(count)], dtype=np.int16),
    }
    return surface, arms


def test_adversarial_mechanism_retains_all_cases_failures_and_group_out_of_fold_evidence() -> None:
    surface, arms = _surface()
    result = evaluate_mechanism(
        surface,
        arms,
        config=RouterConfig(hidden_width=4, epochs=1, folds=2),
    )
    assert len(result["candidate_rows"]) == 320
    assert len(result["decisions"]) == 320
    assert result["arm_rows"]["cellpose_sam"][3]["failed"] is True
    assert result["arm_rows"]["cellpose_sam"][3]["failure_class"] == "RuntimeError"
    assert result["feature_schema"] == list(FEATURE_NAMES)
    assert all(not row["overlap"] for row in result["fold_audit"])
    assert result["protected_surface_created"] is False
    assert result["test_or_reserve_read"] is False


def _report(*, passed: bool) -> dict:
    def rows(*, strong: bool) -> list[dict]:
        output = []
        for index in range(320):
            condition = "fine-froth" if index % 2 == 0 else "coarse-froth"
            output.append(
                {
                    "sample_id": f"sample-{index}",
                    "group_id": f"group-{index // 2}",
                    "condition_id": condition,
                    "appearance_index": index % 2,
                    "failed": False,
                    "ap": 0.8 if strong else 0.5,
                    "boundary_fscore": 0.8 if strong else 0.5,
                    "d32_relative_error": 0.05 if strong else 0.1,
                    "bsd_wasserstein": 0.5 if strong else 1.0,
                    "merges": 5 if strong else 10,
                    "splits": 0 if strong else 2,
                }
            )
        return output

    comparator_rows = rows(strong=False)
    candidate_rows = rows(strong=passed)
    arm_rows = {
        "n1": comparator_rows,
        "cellpose_sam": comparator_rows,
        "morph_affinity": candidate_rows,
    }
    summaries = {
        name: aggregate_rows(block, split="working-crossfit")
        for name, block in {**arm_rows, "candidate": candidate_rows}.items()
    }
    for summary in summaries.values():
        summary.pop("rows")
    clauses = _calibration_clauses(
        summaries["candidate"], summaries["n1"], summaries["cellpose_sam"]
    )
    chosen = "morph_affinity" if passed else "n1"
    config = RouterConfig()
    member_predictions = np.zeros(
        (320, 3, len(ARM_NAMES), 6), dtype=np.float64
    )
    chosen_index = ARM_NAMES.index(chosen)
    member_predictions[:, :, chosen_index, 0] = 1.0
    decisions = [select_arm(member_predictions[index])[1] for index in range(320)]
    groups = [f"group-{index // 2}" for index in range(320)]
    assignments = group_folds(groups, config.folds)
    group_array = np.asarray(groups)
    audits = []
    for fold in range(config.folds):
        evaluation = assignments == fold
        audits.append(
            {
                "fold": fold,
                "training_groups": sorted(set(group_array[~evaluation].tolist())),
                "evaluation_groups": sorted(set(group_array[evaluation].tolist())),
                "overlap": [],
            }
        )
    return {
        "schema": "frothseg.pareto-router-mechanism/v1",
        "candidate": "ParetoRouter",
        "surface": "test working surface",
        "passed": all(clauses.values()),
        "clauses": clauses,
        "summaries": summaries,
        "arm_allocation": {name: 320 if name == chosen else 0 for name in ARM_NAMES},
        "feature_schema": list(FEATURE_NAMES),
        "router_config": {
            "hidden_width": config.hidden_width,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "folds": config.folds,
            "seeds": list(config.seeds),
        },
        "fold_audit": audits,
        "fold_assignments": assignments.tolist(),
        "member_predictions": member_predictions.tolist(),
        "decisions": decisions,
        "candidate_rows": candidate_rows,
        "arm_rows": arm_rows,
        "protected_surface_created": False,
        "test_or_reserve_read": False,
    }


def test_adversarial_result_is_authenticated_and_null_refuses_protected_evaluation(tmp_path: Path) -> None:
    record_mechanism_result(tmp_path, _report(passed=False), test_only=True)
    assert verify_mechanism_result(tmp_path)["passed"] is False
    with pytest.raises(RuntimeError, match="prohibited"):
        authorize_protected_evaluation(tmp_path)
    path = tmp_path / "mechanism-result.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["candidate"] = "tampered"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(RuntimeError, match="digest mismatch"):
        verify_mechanism_result(tmp_path)


def test_adversarial_only_authenticated_pass_authorizes_later_protocol(tmp_path: Path) -> None:
    record_mechanism_result(tmp_path, _report(passed=True), test_only=True)
    assert authorize_protected_evaluation(tmp_path)["passed"] is True


def test_adversarial_forged_router_config_or_candidate_decision_is_refused(tmp_path: Path) -> None:
    config_forgery = _report(passed=True)
    config_forgery["router_config"]["epochs"] -= 1
    with pytest.raises(RuntimeError, match="preregistration"):
        record_mechanism_result(tmp_path / "config", config_forgery, test_only=True)

    decision_forgery = _report(passed=True)
    decision_forgery["candidate_rows"] = [
        dict(row) for row in decision_forgery["candidate_rows"]
    ]
    decision_forgery["candidate_rows"][0] = decision_forgery["arm_rows"]["n1"][0]
    summary = aggregate_rows(decision_forgery["candidate_rows"], split="working-crossfit")
    summary.pop("rows")
    decision_forgery["summaries"]["candidate"] = summary
    clauses = _calibration_clauses(
        summary,
        decision_forgery["summaries"]["n1"],
        decision_forgery["summaries"]["cellpose_sam"],
    )
    decision_forgery["clauses"] = clauses
    decision_forgery["passed"] = all(clauses.values())
    with pytest.raises(RuntimeError, match="arm decision"):
        record_mechanism_result(tmp_path / "decision", decision_forgery, test_only=True)
