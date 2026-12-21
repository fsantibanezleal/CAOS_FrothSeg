"""Fixed fresh-development and confirmation admission for MorphAffinity."""

from __future__ import annotations

from typing import Mapping, Sequence

from research.frontier.lamella_refine.admission import (
    aggregate_rows,
    condition_stratified_group_bootstrap,
)

ARM_NAMES = ("candidate", "n1", "cellpose_sam")
DEVELOPMENT_MARGIN = 0.03744
CONFIRMATION_CELLPOSE_MARGIN = 0.011828125
CONDITION_FLOOR = -0.05
DEVELOPMENT_BOOTSTRAP_SEED = 2027010703
CONFIRMATION_BOOTSTRAP_SEED = 2027010704
BOOTSTRAP_RESAMPLES = 10_000


def _preservation(candidate: Mapping, comparator: Mapping, *, name: str) -> dict[str, bool]:
    candidate_conditions = set(candidate["condition_mean_ap"])
    comparator_conditions = set(comparator["condition_mean_ap"])
    return {
        f"all_conditions_retained_against_{name}": candidate_conditions == comparator_conditions
        and len(candidate_conditions) == 16,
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
        f"condition_floor_against_{name}": candidate_conditions == comparator_conditions
        and all(
            candidate["condition_mean_ap"][condition]
            - comparator["condition_mean_ap"][condition]
            >= CONDITION_FLOOR
            for condition in candidate_conditions
        ),
    }


def admission(arms: Mapping[str, Sequence[Mapping]], *, split: str) -> dict:
    if split not in {"fresh-development", "confirmation"}:
        raise ValueError("N7 admission surface must be fresh-development or confirmation")
    if set(arms) != set(ARM_NAMES):
        raise ValueError("N7 evaluation requires candidate, n1, and cellpose_sam")
    ids = [{str(row["sample_id"]) for row in arms[name]} for name in ARM_NAMES]
    if ids[0] != ids[1] or ids[0] != ids[2] or len(ids[0]) != 256:
        raise ValueError("N7 arms must contain the same 256 cases")
    summaries = {name: aggregate_rows(arms[name], split=split) for name in ARM_NAMES}
    candidate = summaries["candidate"]
    stronger_name = max(("n1", "cellpose_sam"), key=lambda name: summaries[name]["mean_ap"])
    stronger = summaries[stronger_name]
    seed = DEVELOPMENT_BOOTSTRAP_SEED if split == "fresh-development" else CONFIRMATION_BOOTSTRAP_SEED
    intervals = {
        name: condition_stratified_group_bootstrap(
            arms["candidate"], arms[name], seed=seed, resamples=BOOTSTRAP_RESAMPLES,
            groups_per_condition=8,
        )
        for name in ("n1", "cellpose_sam")
    }
    clauses = {
        "mean_ap_above_both": candidate["mean_ap"] > summaries["n1"]["mean_ap"]
        and candidate["mean_ap"] > summaries["cellpose_sam"]["mean_ap"],
        "development_margin_against_stronger": split != "fresh-development"
        or candidate["mean_ap"] > stronger["mean_ap"] + DEVELOPMENT_MARGIN,
        "n1_interval_above_zero": intervals["n1"]["lower_95"] > 0.0,
        "cellpose_interval_above_threshold": intervals["cellpose_sam"]["lower_95"]
        > (0.0 if split == "fresh-development" else CONFIRMATION_CELLPOSE_MARGIN),
    }
    for name in ("n1", "cellpose_sam"):
        clauses.update(_preservation(candidate, summaries[name], name=name))
    return {
        "passed": all(clauses.values()),
        "split": split,
        "stronger_comparator": stronger_name,
        "bootstrap_seed": seed,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "clauses": clauses,
        "intervals": intervals,
        "summaries": {
            name: {key: value for key, value in summary.items() if key != "rows"}
            for name, summary in summaries.items()
        },
    }
