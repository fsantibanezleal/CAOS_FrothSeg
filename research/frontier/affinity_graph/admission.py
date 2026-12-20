"""Fixed N5 mechanism, development, and confirmation admission decisions."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

ARM_NAMES = ("candidate", "n1", "cellpose_sam")
DEVELOPMENT_MARGIN = 0.03744
CONFIRMATION_CELLPOSE_MARGIN = 0.011828125
CONDITION_FLOOR = -0.05
DEVELOPMENT_BOOTSTRAP_SEED = 2026123003
CONFIRMATION_BOOTSTRAP_SEED = 2026123004
BOOTSTRAP_RESAMPLES = 10_000


def aggregate_rows(rows: Sequence[Mapping], *, split: str) -> dict:
    materialized = [dict(row) for row in rows]
    if not materialized or len({row["sample_id"] for row in materialized}) != len(materialized):
        raise ValueError("evaluation rows must be nonempty and sample-unique")
    metric_keys = (
        "ap",
        "boundary_fscore",
        "d32_relative_error",
        "bsd_wasserstein",
        "merges",
        "splits",
    )
    for row in materialized:
        if not row.get("group_id") or not row.get("condition_id"):
            raise ValueError("every N5 row requires group and condition identity")
        if any(key not in row or not np.isfinite(float(row[key])) for key in metric_keys):
            raise ValueError("every N5 metric row must be complete and finite")
    conditions: dict[str, list[dict]] = defaultdict(list)
    for row in materialized:
        conditions[str(row["condition_id"])].append(row)
    if "fine-froth" not in conditions or "coarse-froth" not in conditions:
        raise ValueError("fine-froth and coarse-froth strata are required")

    def mean(block, key):
        return float(np.mean([float(row[key]) for row in block]))

    return {
        "split": split,
        "n": len(materialized),
        "mean_ap": mean(materialized, "ap"),
        "mean_exact_boundary_fscore": mean(materialized, "boundary_fscore"),
        "mean_d32_relative_error": mean(materialized, "d32_relative_error"),
        "mean_bsd_wasserstein": mean(materialized, "bsd_wasserstein"),
        "fine_froth_mean_merges": mean(conditions["fine-froth"], "merges"),
        "coarse_froth_mean_splits": mean(conditions["coarse-froth"], "splits"),
        "condition_mean_ap": {
            name: mean(block, "ap") for name, block in sorted(conditions.items())
        },
        "failure_count": sum(bool(row.get("failed")) for row in materialized),
        "rows": materialized,
    }


def mechanism_admission(baseline: Mapping, oracle: Mapping) -> dict:
    delta = float(oracle["mean_ap"]) - float(baseline["mean_ap"])
    clauses = {
        "ap_delta_strictly_over_0_05": delta > 0.05,
        "exact_boundary_not_worse": float(oracle["mean_exact_boundary_fscore"])
        >= float(baseline["mean_exact_boundary_fscore"]),
        "fine_merges_lower": float(oracle["fine_froth_mean_merges"])
        < float(baseline["fine_froth_mean_merges"]),
        "coarse_splits_lower": float(oracle["coarse_froth_mean_splits"])
        < float(baseline["coarse_froth_mean_splits"]),
        "d32_not_worse": float(oracle["mean_d32_relative_error"])
        <= float(baseline["mean_d32_relative_error"]),
        "bsd_not_worse": float(oracle["mean_bsd_wasserstein"])
        <= float(baseline["mean_bsd_wasserstein"]),
    }
    return {"passed": all(clauses.values()), "ap_delta": delta, "clauses": clauses}


def paired_group_bootstrap(
    candidate_rows: Sequence[Mapping],
    comparator_rows: Sequence[Mapping],
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    candidate = {str(row["sample_id"]): row for row in candidate_rows}
    comparator = {str(row["sample_id"]): row for row in comparator_rows}
    if set(candidate) != set(comparator):
        raise ValueError("bootstrap arms require identical sample ids")
    by_group: dict[tuple[str, str], list[float]] = defaultdict(list)
    for sample_id, row in candidate.items():
        other = comparator[sample_id]
        if row["group_id"] != other["group_id"] or row["condition_id"] != other["condition_id"]:
            raise ValueError("bootstrap arms are not paired")
        key = (str(row["condition_id"]), str(row["group_id"]))
        by_group[key].append(float(row["ap"]) - float(other["ap"]))
    conditions: dict[str, list[float]] = defaultdict(list)
    for (condition, _group), values in by_group.items():
        conditions[condition].append(float(np.mean(values)))
    rng = np.random.default_rng(seed)
    samples = np.empty(resamples, np.float64)
    for index in range(resamples):
        strata = []
        for name in sorted(conditions):
            values = np.asarray(conditions[name], np.float64)
            strata.extend(rng.choice(values, size=len(values), replace=True).tolist())
        samples[index] = float(np.mean(strata))
    observed = float(np.mean([value for values in conditions.values() for value in values]))
    return {
        "observed": observed,
        "lower_95": float(np.quantile(samples, 0.025)),
        "upper_95": float(np.quantile(samples, 0.975)),
        "seed": seed,
        "resamples": resamples,
    }


def _preservation(candidate: Mapping, comparator: Mapping, *, name: str) -> dict:
    return {
        f"exact_boundary_not_worse_than_{name}": candidate["mean_exact_boundary_fscore"]
        >= comparator["mean_exact_boundary_fscore"],
        f"d32_not_worse_than_{name}": candidate["mean_d32_relative_error"]
        <= comparator["mean_d32_relative_error"],
        f"bsd_not_worse_than_{name}": candidate["mean_bsd_wasserstein"]
        <= comparator["mean_bsd_wasserstein"],
        f"fine_merges_not_worse_than_{name}": candidate["fine_froth_mean_merges"]
        <= comparator["fine_froth_mean_merges"],
        f"coarse_splits_not_worse_than_{name}": candidate["coarse_froth_mean_splits"]
        <= comparator["coarse_froth_mean_splits"],
        f"condition_floor_against_{name}": all(
            candidate["condition_mean_ap"][condition]
            - comparator["condition_mean_ap"][condition]
            >= CONDITION_FLOOR
            for condition in candidate["condition_mean_ap"]
        ),
    }


def admission(arms: Mapping[str, Sequence[Mapping]], *, split: str) -> dict:
    if split not in {"validation", "confirmation"}:
        raise ValueError("N5 admission surface must be validation or confirmation")
    if set(arms) != set(ARM_NAMES):
        raise ValueError("N5 evaluation requires candidate, n1, and cellpose_sam")
    ids = [{str(row["sample_id"]) for row in arms[name]} for name in ARM_NAMES]
    if ids[0] != ids[1] or ids[0] != ids[2]:
        raise ValueError("N5 evaluation arms must contain identical cases")
    summaries = {name: aggregate_rows(arms[name], split=split) for name in ARM_NAMES}
    candidate = summaries["candidate"]
    stronger_name = max(("n1", "cellpose_sam"), key=lambda name: summaries[name]["mean_ap"])
    stronger = summaries[stronger_name]
    seed = DEVELOPMENT_BOOTSTRAP_SEED if split == "validation" else CONFIRMATION_BOOTSTRAP_SEED
    intervals = {
        name: paired_group_bootstrap(arms["candidate"], arms[name], seed=seed)
        for name in ("n1", "cellpose_sam")
    }
    clauses = {
        "mean_ap_above_both": candidate["mean_ap"] > summaries["n1"]["mean_ap"]
        and candidate["mean_ap"] > summaries["cellpose_sam"]["mean_ap"],
        "development_margin_against_reference": split != "validation"
        or candidate["mean_ap"] > stronger["mean_ap"] + DEVELOPMENT_MARGIN,
        "n1_interval_above_zero": intervals["n1"]["lower_95"] > 0.0,
        "cellpose_interval_above_threshold": intervals["cellpose_sam"]["lower_95"]
        > (0.0 if split == "validation" else CONFIRMATION_CELLPOSE_MARGIN),
    }
    for name in ("n1", "cellpose_sam"):
        clauses.update(_preservation(candidate, summaries[name], name=name))
    return {
        "passed": all(clauses.values()),
        "split": split,
        "stronger_comparator": stronger_name,
        "clauses": clauses,
        "intervals": intervals,
        "summaries": {
            name: {key: value for key, value in summary.items() if key != "rows"}
            for name, summary in summaries.items()
        },
    }
