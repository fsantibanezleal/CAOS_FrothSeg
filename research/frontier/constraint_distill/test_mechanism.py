from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from research.frontier.lamella_refine.admission import aggregate_rows
from research.frontier.morph_affinity.selector import _calibration_clauses
from research.frontier.pareto_router.features import ARM_NAMES, FEATURE_NAMES
from research.frontier.pareto_router.router import group_folds

from .distiller import DistillerConfig, choose_arm
from .mechanism import authorize_protected_design, record_result, verify_result


def _report(*, passed: bool) -> dict:
    def rows(ap: float, boundary: float, d32: float, bsd: float, merges: int, splits: int) -> list[dict]:
        conditions = ["fine-froth", "coarse-froth"]
        return [
            {
                "sample_id": f"sample-{index}", "group_id": f"group-{index // 2}",
                "condition_id": conditions[index % 2], "appearance_index": index % 2,
                "failed": False, "ap": ap, "boundary_fscore": boundary,
                "d32_relative_error": d32, "bsd_wasserstein": bsd,
                "merges": merges, "splits": splits,
            }
            for index in range(320)
        ]

    comparator = rows(0.5, 0.6, 0.1, 1.0, 10, 2)
    candidate = rows(0.8, 0.8, 0.05, 0.5, 5, 1) if passed else comparator
    arm_rows = {"n1": comparator, "cellpose_sam": comparator, "morph_affinity": candidate}
    summaries = {
        name: aggregate_rows(block, split="working-crossfit")
        for name, block in {**arm_rows, "candidate": candidate}.items()
    }
    for summary in summaries.values():
        summary.pop("rows")
    clauses = _calibration_clauses(summaries["candidate"], summaries["n1"], summaries["cellpose_sam"])
    choice = 2 if passed else 0
    outputs = np.zeros((320, 3, 2), np.float64)
    outputs[:, :, 0] = choice
    outputs[:, :, 1] = 0.1
    decisions = [choose_arm(outputs[index])[1] for index in range(320)]
    groups = [f"group-{index // 2}" for index in range(320)]
    assignments = group_folds(groups, 5)
    group_array = np.asarray(groups)
    audits = []
    for fold in range(5):
        evaluation = assignments == fold
        audits.append(
            {
                "fold": fold,
                "training_groups": sorted(set(group_array[~evaluation].tolist())),
                "evaluation_groups": sorted(set(group_array[evaluation].tolist())),
                "overlap": [],
                "oracle_allocation": [0, 0, int(np.sum(~evaluation))],
            }
        )
    return {
        "schema": "frothseg.constraint-distill-mechanism/v1",
        "candidate": "ConstraintDistill",
        "surface": "test working surface",
        "passed": all(clauses.values()), "clauses": clauses, "summaries": summaries,
        "arm_allocation": {name: 320 if index == choice else 0 for index, name in enumerate(ARM_NAMES)},
        "feature_schema": list(FEATURE_NAMES), "distiller_config": DistillerConfig().as_dict(),
        "fold_audit": audits, "fold_assignments": assignments.tolist(),
        "member_outputs": outputs.tolist(), "decisions": decisions,
        "candidate_rows": candidate, "arm_rows": arm_rows,
        "protected_surface_created": False, "test_or_reserve_read": False,
    }


def test_adversarial_authenticated_null_refuses_protected_design_and_tampering(tmp_path: Path) -> None:
    unused = tmp_path / "unused-n8"
    record_result(tmp_path, unused, _report(passed=False), test_only=True)
    assert verify_result(tmp_path, unused)["passed"] is False
    with pytest.raises(RuntimeError, match="prohibited"):
        authorize_protected_design(tmp_path, unused)
    result = tmp_path / "mechanism-result.json"
    document = json.loads(result.read_text(encoding="utf-8"))
    document["candidate"] = "tampered"
    result.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(RuntimeError, match="digest mismatch"):
        verify_result(tmp_path, unused)


def test_adversarial_only_complete_authenticated_pass_authorizes_protected_design(tmp_path: Path) -> None:
    unused = tmp_path / "unused-n8"
    record_result(tmp_path, unused, _report(passed=True), test_only=True)
    assert authorize_protected_design(tmp_path, unused)["passed"] is True


def test_adversarial_config_and_candidate_row_forgery_are_refused(tmp_path: Path) -> None:
    unused = tmp_path / "unused-n8"
    config = _report(passed=True)
    config["distiller_config"]["epochs"] -= 1
    with pytest.raises(RuntimeError, match="configuration"):
        record_result(tmp_path / "config", unused, config, test_only=True)

    decision = _report(passed=True)
    decision["candidate_rows"] = [dict(row) for row in decision["candidate_rows"]]
    decision["candidate_rows"][0] = decision["arm_rows"]["n1"][0]
    summary = aggregate_rows(decision["candidate_rows"], split="working-crossfit")
    summary.pop("rows")
    decision["summaries"]["candidate"] = summary
    decision["clauses"] = _calibration_clauses(
        summary, decision["summaries"]["n1"], decision["summaries"]["cellpose_sam"]
    )
    decision["passed"] = all(decision["clauses"].values())
    with pytest.raises(RuntimeError, match="decision"):
        record_result(tmp_path / "decision", unused, decision, test_only=True)

