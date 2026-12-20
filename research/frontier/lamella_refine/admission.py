"""Fixed BS-3 mechanism, development, and confirmation admission rules."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

MECHANISM_MARGIN = 0.03744
EXACT_BOUNDARY_GAIN = 0.05
CONFIRMATION_CELLPOSE_MARGIN = 0.011828125
CONDITION_FLOOR = -0.05
FAILURE_BSD = 192.0 * np.sqrt(2.0)
ARM_NAMES = ("candidate", "n1", "cellpose_sam")
CANONICAL_CONDITIONS = (
    "bursting",
    "coarse-froth",
    "dark-defocus-compound",
    "defocus",
    "edge-framing",
    "fine-froth",
    "glare-motion-compound",
    "glare-storm",
    "high-load",
    "low-light-noise",
    "microbubble-cloud",
    "mono-clean",
    "motion-fast",
    "poly-normal",
    "watery",
    "wide-bimodal-proxy",
)
DEVELOPMENT_BOOTSTRAP_SEED = 2026121603
CONFIRMATION_BOOTSTRAP_SEED = 2026121604
BOOTSTRAP_RESAMPLES = 10_000
LEARNED_V2_SHA256 = "55b1ddd92237eca931ac242a662e05e97562a9cf749cf71b8f4b96229ba4340e"


def failure_row(
    *,
    sample_id: str,
    group_id: str,
    condition_id: str,
    appearance_index: int,
    n_gt: int,
    failure_class: str,
    message: str,
) -> dict:
    """Return the single finite penalty row shared by every confirmation arm."""

    penalty = max(int(n_gt), 1)
    return {
        "sample_id": sample_id,
        "group_id": group_id,
        "condition_id": condition_id,
        "appearance_index": int(appearance_index),
        "failed": True,
        "failure_class": str(failure_class),
        "failure_message": str(message),
        "ap": 0.0,
        "ap50": 0.0,
        "ap75": 0.0,
        "pq": 0.0,
        "sq": 0.0,
        "rq": 0.0,
        "boundary_precision": 0.0,
        "boundary_recall": 0.0,
        "boundary_fscore": 0.0,
        "nGt": int(n_gt),
        "nPred": 0,
        "tp": 0,
        "fp": 0,
        "fn": int(n_gt),
        "merges": penalty,
        "splits": penalty,
        "count_absolute_error": penalty,
        "count_relative_error": 1.0,
        "d32_relative_error": 1.0,
        "bsd_wasserstein": float(FAILURE_BSD),
        "bsd_w": float(FAILURE_BSD),
    }


def _mean(rows: Sequence[Mapping], key: str) -> float:
    values = [float(row[key]) for row in rows]
    if not values or not np.all(np.isfinite(values)):
        raise ValueError(f"metric {key} must be present and finite on every row")
    return float(np.mean(values))


def aggregate_rows(rows: Sequence[Mapping], *, split: str) -> dict:
    """Aggregate without filtering failures or missing values from denominators."""

    materialized = list(rows)
    if not materialized:
        raise ValueError("cannot aggregate an empty evaluation")
    required = (
        "sample_id",
        "group_id",
        "condition_id",
        "ap",
        "boundary_fscore",
        "d32_relative_error",
        "bsd_wasserstein",
        "merges",
        "splits",
    )
    for index, row in enumerate(materialized):
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"row {index} lacks required metrics: {missing}")
    sample_ids = [str(row["sample_id"]) for row in materialized]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("evaluation contains duplicate sample ids")
    for row in materialized:
        if row.get("failed"):
            expected = failure_row(
                sample_id=str(row["sample_id"]),
                group_id=str(row["group_id"]),
                condition_id=str(row["condition_id"]),
                appearance_index=int(row["appearance_index"]),
                n_gt=int(row["nGt"]),
                failure_class=str(row["failure_class"]),
                message=str(row["failure_message"]),
            )
            for key, value in expected.items():
                if row.get(key) != value:
                    raise ValueError(f"failed row changes frozen penalty {key}")
    conditions: dict[str, list[Mapping]] = defaultdict(list)
    for row in materialized:
        conditions[str(row["condition_id"])].append(row)
    condition_mean_ap = {condition: _mean(block, "ap") for condition, block in sorted(conditions.items())}
    if "fine-froth" not in conditions or "coarse-froth" not in conditions:
        raise ValueError("evaluation must contain fine-froth and coarse-froth strata")
    fine = conditions["fine-froth"]
    coarse = conditions["coarse-froth"]
    return {
        "split": split,
        "n": len(materialized),
        "condition_counts": {condition: len(block) for condition, block in sorted(conditions.items())},
        "mean_ap": _mean(materialized, "ap"),
        "mean_exact_boundary_fscore": _mean(materialized, "boundary_fscore"),
        "mean_d32_relative_error": _mean(materialized, "d32_relative_error"),
        "mean_bsd_wasserstein": _mean(materialized, "bsd_wasserstein"),
        "fine_froth_mean_merges": _mean(fine, "merges"),
        "coarse_froth_mean_splits": _mean(coarse, "splits"),
        "condition_mean_ap": condition_mean_ap,
        "failure_count": sum(bool(row.get("failed")) for row in materialized),
        "rows": materialized,
    }


@dataclass(frozen=True)
class PairedEvaluation:
    rows: Mapping[str, tuple[Mapping, ...]]
    comparator_bindings: Mapping[str, Mapping]
    groups_per_condition: int
    split: str
    input_sha256: str


def _canonical_digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _freeze_rows(rows: Sequence[Mapping]) -> tuple[Mapping, ...]:
    # Copy each input so later caller mutation cannot alter a registered evaluation.
    return tuple(MappingProxyType(dict(row)) for row in rows)


def _expected_surface(split: str, groups_per_condition: int) -> None:
    expected = {"validation": 2, "confirmation": 8}
    if split not in expected or groups_per_condition != expected[split]:
        raise ValueError("paired evaluation requires validation/2 or confirmation/8 groups per condition")


def _surface(rows: Sequence[Mapping]) -> dict[str, tuple[str, str, int]]:
    return {
        str(row["sample_id"]): (
            str(row["condition_id"]),
            str(row["group_id"]),
            int(row["appearance_index"]),
        )
        for row in rows
    }


def _build_paired_evaluation(
    arms: Mapping[str, Sequence[Mapping]],
    *,
    comparator_bindings: Mapping[str, Mapping],
    expected_comparator_bindings: Mapping[str, Mapping],
    expected_surface: Mapping[str, tuple[str, str, int]],
    groups_per_condition: int,
    split: str,
) -> PairedEvaluation:
    if set(arms) != set(ARM_NAMES):
        raise ValueError("paired evaluation requires candidate, n1, and cellpose_sam arms")
    if comparator_bindings != expected_comparator_bindings:
        raise ValueError("paired evaluation comparator bindings differ from the authenticated release")
    if set(comparator_bindings) != {"n1", "cellpose_sam"} or not all(comparator_bindings.values()):
        raise ValueError("paired evaluation requires authenticated comparator bindings")
    _expected_surface(split, groups_per_condition)
    normalized = {name: _freeze_rows(rows) for name, rows in arms.items()}
    reference_surface = None
    expected_conditions = None
    expected_count = 16 * groups_per_condition * 2
    for name in ARM_NAMES:
        rows = normalized[name]
        if len(rows) != expected_count:
            raise ValueError(f"{name}: expected {expected_count} rows, got {len(rows)}")
        surface = {}
        conditions: dict[str, set[str]] = defaultdict(set)
        appearances: dict[tuple[str, str], set[int]] = defaultdict(set)
        for row in rows:
            sample_id = str(row["sample_id"])
            if sample_id in surface:
                raise ValueError(f"{name}: duplicate sample id {sample_id}")
            key = (str(row["condition_id"]), str(row["group_id"]), int(row["appearance_index"]))
            surface[sample_id] = key
            conditions[key[0]].add(key[1])
            appearances[(key[0], key[1])].add(key[2])
        if set(conditions) != set(CANONICAL_CONDITIONS) or any(
            len(groups) != groups_per_condition for groups in conditions.values()
        ):
            raise ValueError(f"{name}: condition/group counts differ from the registered surface")
        if any(values != {0, 1} for values in appearances.values()):
            raise ValueError(f"{name}: every group requires exactly appearance indices 0 and 1")
        if "fine-froth" not in conditions or "coarse-froth" not in conditions:
            raise ValueError(f"{name}: fine/coarse strata are required")
        if reference_surface is None:
            reference_surface = surface
            expected_conditions = set(conditions)
        elif surface != reference_surface or set(conditions) != expected_conditions:
            raise ValueError("all three arms must contain identical sample/condition/group/appearance rows")
        if surface != dict(expected_surface):
            raise ValueError(f"{name}: rows differ from the authenticated canonical case surface")
        aggregate_rows(rows, split=split)
    digest_input = {
        "split": split,
        "groups_per_condition": groups_per_condition,
        "rows": {name: [dict(row) for row in normalized[name]] for name in ARM_NAMES},
        "comparator_bindings": comparator_bindings,
    }
    return PairedEvaluation(
        MappingProxyType(normalized),
        MappingProxyType(
            {name: MappingProxyType(dict(value)) for name, value in comparator_bindings.items()}
        ),
        groups_per_condition,
        split,
        _canonical_digest(digest_input),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _development_surface() -> dict[str, tuple[str, str, int]]:
    cache_path = Path(__file__).resolve().parents[3] / "data/cache/learned-v2-192.npz"
    if _sha256(cache_path) != LEARNED_V2_SHA256:
        raise RuntimeError("learned-v2 cache path/hash differs from the preregistered development surface")
    with np.load(cache_path, allow_pickle=False) as archive:
        selected = np.flatnonzero(archive["splits"] == "validation")
        rows = []
        for index in selected:
            sample_id = str(archive["sample_ids"][index])
            suffix = sample_id.rsplit("-a", 1)[-1]
            if not suffix.isdigit():
                raise RuntimeError("development sample id does not encode an appearance index")
            rows.append(
                {
                    "sample_id": sample_id,
                    "group_id": str(archive["group_ids"][index]),
                    "condition_id": str(archive["conditions"][index]),
                    "appearance_index": int(suffix),
                }
            )
    return _surface(rows)


def build_paired_evaluation(
    arms: Mapping[str, Sequence[Mapping]],
    *,
    split: str,
    output: Path | None = None,
) -> PairedEvaluation:
    """Bind an evaluation to canonical cases and current sealed comparator releases."""

    from .protocol import canonical_comparator_bindings, verify_sealed_surface

    current_bindings = canonical_comparator_bindings()
    if split == "validation":
        expected_surface = _development_surface()
        groups = 2
        sealed_bindings = current_bindings
    elif split == "confirmation":
        if output is None:
            raise ValueError("confirmation paired evaluation requires the sealed output root")
        manifest = verify_sealed_surface(output)["manifest"]
        sealed_bindings = manifest["comparators"]
        if current_bindings != sealed_bindings:
            raise RuntimeError("sealed and current comparator bindings differ")
        expected_surface = _surface(manifest["rows"])
        groups = 8
    else:
        raise ValueError("paired evaluation split must be validation or confirmation")
    return _build_paired_evaluation(
        arms,
        comparator_bindings=current_bindings,
        expected_comparator_bindings=sealed_bindings,
        expected_surface=expected_surface,
        groups_per_condition=groups,
        split=split,
    )


def mechanism_admission(baseline: Mapping, oracle: Mapping) -> dict:
    ap_delta = float(oracle["mean_ap"]) - float(baseline["mean_ap"])
    clauses = {
        "ap_headroom_over_0_03744": float(oracle["mean_ap"]) > float(baseline["mean_ap"]) + MECHANISM_MARGIN,
        "exact_boundary_gain_at_least_0_05": float(oracle["mean_exact_boundary_fscore"])
        >= float(baseline["mean_exact_boundary_fscore"]) + EXACT_BOUNDARY_GAIN,
        "fine_merges_improve": float(oracle["fine_froth_mean_merges"])
        < float(baseline["fine_froth_mean_merges"]),
        "coarse_splits_improve": float(oracle["coarse_froth_mean_splits"])
        < float(baseline["coarse_froth_mean_splits"]),
    }
    return {
        "clauses": clauses,
        "passed": all(clauses.values()),
        "ap_delta": ap_delta,
        "exact_boundary_delta": (
            float(oracle["mean_exact_boundary_fscore"]) - float(baseline["mean_exact_boundary_fscore"])
        ),
    }


def _common_clauses(candidate: Mapping, comparator: Mapping, *, name: str) -> dict:
    candidate_conditions = candidate["condition_mean_ap"]
    comparator_conditions = comparator["condition_mean_ap"]
    if set(candidate_conditions) != set(comparator_conditions):
        raise ValueError(f"candidate and {name} condition sets differ")
    deltas = {
        condition: float(candidate_conditions[condition]) - float(comparator_conditions[condition])
        for condition in candidate_conditions
    }
    return {
        f"{name}_condition_floor": min(deltas.values()) >= CONDITION_FLOOR,
        f"{name}_exact_boundary": float(candidate["mean_exact_boundary_fscore"])
        >= float(comparator["mean_exact_boundary_fscore"]),
        f"{name}_d32": float(candidate["mean_d32_relative_error"])
        <= float(comparator["mean_d32_relative_error"]),
        f"{name}_bsd": float(candidate["mean_bsd_wasserstein"]) <= float(comparator["mean_bsd_wasserstein"]),
        f"{name}_fine_merges": float(candidate["fine_froth_mean_merges"])
        < float(comparator["fine_froth_mean_merges"]),
        f"{name}_coarse_splits": float(candidate["coarse_froth_mean_splits"])
        < float(comparator["coarse_froth_mean_splits"]),
    }


def development_admission(
    paired: PairedEvaluation,
) -> dict:
    if not isinstance(paired, PairedEvaluation):
        raise ValueError("development requires an authenticated paired evaluation")
    _expected_surface(paired.split, paired.groups_per_condition)
    if paired.split != "validation":
        raise ValueError("development admission requires the validation surface")
    summaries = {name: aggregate_rows(paired.rows[name], split=paired.split) for name in ARM_NAMES}
    bootstrap = {
        name: condition_stratified_group_bootstrap(
            paired.rows["candidate"],
            paired.rows[name],
            seed=DEVELOPMENT_BOOTSTRAP_SEED,
            resamples=BOOTSTRAP_RESAMPLES,
            groups_per_condition=paired.groups_per_condition,
        )
        for name in ("n1", "cellpose_sam")
    }
    candidate, n1, cellpose_sam = (summaries[name] for name in ARM_NAMES)
    stronger = max(float(n1["mean_ap"]), float(cellpose_sam["mean_ap"]))
    clauses = {
        "ap_over_stronger_plus_0_03744": float(candidate["mean_ap"]) > stronger + MECHANISM_MARGIN,
        "n1_bootstrap_lower_positive": float(bootstrap["n1"]["lower_95"]) > 0.0,
        "cellpose_bootstrap_lower_positive": float(bootstrap["cellpose_sam"]["lower_95"]) > 0.0,
        **_common_clauses(candidate, n1, name="n1"),
        **_common_clauses(candidate, cellpose_sam, name="cellpose_sam"),
    }
    return {
        "schema": "frothseg.lamella-refine-development-admission/v1",
        "clauses": clauses,
        "passed": all(clauses.values()),
        "stronger_comparator_ap": stronger,
        "summaries": summaries,
        "bootstrap": bootstrap,
        "input_sha256": paired.input_sha256,
        "bootstrap_seed": DEVELOPMENT_BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }


def confirmation_admission(
    paired: PairedEvaluation,
) -> dict:
    if not isinstance(paired, PairedEvaluation):
        raise ValueError("confirmation requires an authenticated paired evaluation")
    _expected_surface(paired.split, paired.groups_per_condition)
    if paired.split != "confirmation":
        raise ValueError("confirmation admission requires the confirmation surface")
    summaries = {name: aggregate_rows(paired.rows[name], split=paired.split) for name in ARM_NAMES}
    bootstrap = {
        name: condition_stratified_group_bootstrap(
            paired.rows["candidate"],
            paired.rows[name],
            seed=CONFIRMATION_BOOTSTRAP_SEED,
            resamples=BOOTSTRAP_RESAMPLES,
            groups_per_condition=paired.groups_per_condition,
        )
        for name in ("n1", "cellpose_sam")
    }
    candidate, n1, cellpose_sam = (summaries[name] for name in ARM_NAMES)
    clauses = {
        "cellpose_ci_over_spread": float(bootstrap["cellpose_sam"]["lower_95"])
        > CONFIRMATION_CELLPOSE_MARGIN,
        "n1_ci_positive": float(bootstrap["n1"]["lower_95"]) > 0.0,
        "mean_ap_over_n1": float(candidate["mean_ap"]) > float(n1["mean_ap"]),
        "mean_ap_over_cellpose": float(candidate["mean_ap"]) > float(cellpose_sam["mean_ap"]),
        **_common_clauses(candidate, n1, name="n1"),
        **_common_clauses(candidate, cellpose_sam, name="cellpose_sam"),
    }
    return {
        "schema": "frothseg.lamella-refine-confirmation-admission/v1",
        "clauses": clauses,
        "passed": all(clauses.values()),
        "summaries": summaries,
        "bootstrap": bootstrap,
        "input_sha256": paired.input_sha256,
        "bootstrap_seed": CONFIRMATION_BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }


def condition_stratified_group_bootstrap(
    candidate_rows: Sequence[Mapping],
    comparator_rows: Sequence[Mapping],
    *,
    seed: int,
    resamples: int = 10_000,
    groups_per_condition: int,
) -> dict:
    """Paired bootstrap after averaging appearances inside each independent group."""

    def grouped(rows: Sequence[Mapping]) -> tuple[dict[tuple[str, str], list[float]], dict[str, tuple]]:
        out: dict[tuple[str, str], list[float]] = defaultdict(list)
        surface = {}
        for row in rows:
            sample_id = str(row["sample_id"])
            if sample_id in surface:
                raise ValueError("bootstrap input contains duplicate sample ids")
            condition, group, appearance = (
                str(row["condition_id"]),
                str(row["group_id"]),
                int(row["appearance_index"]),
            )
            surface[sample_id] = (condition, group, appearance)
            out[(condition, group)].append(float(row["ap"]))
        if {condition for condition, _ in out} != set(CANONICAL_CONDITIONS):
            raise ValueError("bootstrap requires the exact canonical 16 conditions")
        counts = defaultdict(int)
        for condition, _ in out:
            counts[condition] += 1
        if any(value != groups_per_condition for value in counts.values()) or any(
            len(values) != 2 for values in out.values()
        ):
            raise ValueError("bootstrap requires registered groups and two appearances per group")
        return out, surface

    left, left_surface = grouped(candidate_rows)
    right, right_surface = grouped(comparator_rows)
    if left_surface != right_surface:
        raise ValueError("paired bootstrap requires identical sample/condition/group/appearance rows")
    by_condition: dict[str, list[float]] = defaultdict(list)
    for key in sorted(left):
        by_condition[key[0]].append(float(np.mean(left[key]) - np.mean(right[key])))
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selected = []
        for values in by_condition.values():
            block = np.asarray(values)
            selected.extend(block[rng.integers(0, len(block), len(block))])
        draws[index] = float(np.mean(selected))
    return {
        "mean_delta": float(np.mean([value for values in by_condition.values() for value in values])),
        "lower_95": float(np.quantile(draws, 0.025)),
        "upper_95": float(np.quantile(draws, 0.975)),
        "resamples": int(resamples),
        "seed": int(seed),
    }
