"""Truth-free MorphAffinity repair, selection, and working calibration."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from research.frontier.lamella_refine.admission import aggregate_rows

CONTAINMENT_THRESHOLDS = (0.50, 0.70, 0.90)
COUNT_RATIO_THRESHOLDS = (0.05, 0.10, 0.20, 0.30)
D32_RATIO_THRESHOLDS = (0.02, 0.05, 0.10, 0.20)
SUPPORT_IOU_THRESHOLDS = (0.80, 0.90, 0.95)
CONTAINMENT_SUPPORT_THRESHOLDS = (0.50, 0.70, 0.90)
CALIBRATION_MARGIN = 0.03
CONDITION_FLOOR = -0.05


@dataclass(frozen=True, order=True)
class SelectorConfig:
    containment_threshold: float
    count_ratio_threshold: float
    d32_ratio_threshold: float
    support_iou_threshold: float
    containment_support_threshold: float

    def as_dict(self) -> dict[str, float]:
        return {
            "containment_threshold": self.containment_threshold,
            "count_ratio_threshold": self.count_ratio_threshold,
            "d32_ratio_threshold": self.d32_ratio_threshold,
            "support_iou_threshold": self.support_iou_threshold,
            "containment_support_threshold": self.containment_support_threshold,
        }

    @classmethod
    def from_mapping(cls, value: Mapping) -> "SelectorConfig":
        expected = set(cls.__dataclass_fields__)
        if set(value) != expected:
            raise ValueError("selector configuration differs from the frozen grid contract")
        config = cls(**{name: float(value[name]) for name in expected})
        if config not in calibration_grid():
            raise ValueError("selector configuration is outside the frozen grid")
        return config


def calibration_grid() -> tuple[SelectorConfig, ...]:
    return tuple(
        SelectorConfig(*values)
        for values in itertools.product(
            CONTAINMENT_THRESHOLDS,
            COUNT_RATIO_THRESHOLDS,
            D32_RATIO_THRESHOLDS,
            SUPPORT_IOU_THRESHOLDS,
            CONTAINMENT_SUPPORT_THRESHOLDS,
        )
    )


def native_calibration_median(
    n1: Sequence[np.ndarray | BaseException],
    cellpose_sam: Sequence[np.ndarray | BaseException],
) -> float:
    """Median d32 across both native calibration arms, including exact empty zeros."""

    if len(n1) != len(cellpose_sam):
        raise ValueError("native calibration arms must have identical lengths")
    values = [
        predicted_d32(item)
        for arm in (n1, cellpose_sam)
        for item in arm
        if not isinstance(item, BaseException)
    ]
    if not values:
        raise RuntimeError("no valid native prediction exists for the calibration median")
    return float(np.median(np.asarray(values, np.float64)))


def _labels(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer) or np.any(array < 0):
        raise ValueError("instance masks must be two-dimensional nonnegative integer arrays")
    return array


def instance_count(labels: np.ndarray) -> int:
    return int(np.count_nonzero(np.unique(_labels(labels)) > 0))


def predicted_d32(labels: np.ndarray) -> float:
    from skimage.measure import regionprops

    array = _labels(labels)
    diameters = np.asarray([region.equivalent_diameter_area for region in regionprops(array)], np.float64)
    if not diameters.size:
        return 0.0
    squared = float(np.sum(diameters**2))
    return float(np.sum(diameters**3) / squared) if squared else 0.0


def foreground_iou(first: np.ndarray, second: np.ndarray) -> float:
    left = _labels(first) > 0
    right = _labels(second) > 0
    if left.shape != right.shape:
        raise ValueError("instance masks must have identical shapes")
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(left & right) / union)


def _associations(candidate: np.ndarray, reference: np.ndarray) -> list[tuple[int, int, float]]:
    candidate = _labels(candidate)
    reference = _labels(reference)
    if candidate.shape != reference.shape:
        raise ValueError("instance masks must have identical shapes")
    rows = []
    for label in np.unique(candidate):
        if label == 0:
            continue
        pixels = candidate == label
        values, counts = np.unique(reference[pixels], return_counts=True)
        positive = values > 0
        if not np.any(positive):
            continue
        values, counts = values[positive], counts[positive]
        best = int(np.argmax(counts))
        rows.append((int(label), int(values[best]), float(counts[best] / np.count_nonzero(pixels))))
    return rows


def mean_containment_support(candidate: np.ndarray, reference: np.ndarray) -> float:
    rows = _associations(candidate, reference)
    return float(np.mean([row[2] for row in rows])) if rows else 0.0


def consensus_repair(
    n5: np.ndarray,
    cellpose_sam: np.ndarray,
    *,
    containment_threshold: float,
) -> tuple[np.ndarray, float]:
    """Merge only eligible N5 fragments; never add or remove N5 foreground pixels."""

    if containment_threshold not in CONTAINMENT_THRESHOLDS:
        raise ValueError("containment threshold is outside the frozen calibration grid")
    source = _labels(n5)
    repaired = source.copy()
    eligible = [row for row in _associations(source, cellpose_sam) if row[2] >= containment_threshold]
    by_reference: dict[int, list[int]] = {}
    for candidate_label, reference_label, _support in eligible:
        by_reference.setdefault(reference_label, []).append(candidate_label)
    for labels in by_reference.values():
        target = min(labels)
        for label in labels:
            repaired[source == label] = target
    if not np.array_equal(repaired > 0, source > 0):
        raise RuntimeError("MorphAffinity repair changed N5 foreground support")
    support = float(np.mean([row[2] for row in eligible])) if eligible else 0.0
    return repaired, support


def _relative_difference(candidate: float, reference: float) -> float:
    if reference == 0.0:
        return 0.0 if candidate == 0.0 else float("inf")
    return abs(candidate - reference) / abs(reference)


def truth_free_features(candidate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    return {
        "count_ratio": _relative_difference(float(instance_count(candidate)), float(instance_count(reference))),
        "d32_ratio": _relative_difference(predicted_d32(candidate), predicted_d32(reference)),
        "support_iou": foreground_iou(candidate, reference),
        "containment_support": mean_containment_support(candidate, reference),
    }


def _eligible(features: Mapping[str, float], config: SelectorConfig) -> bool:
    return (
        np.isfinite(list(features.values())).all()
        and features["count_ratio"] <= config.count_ratio_threshold
        and features["d32_ratio"] <= config.d32_ratio_threshold
        and features["support_iou"] >= config.support_iou_threshold
        and features["containment_support"] >= config.containment_support_threshold
    )


def select_case(
    *,
    n5: np.ndarray | BaseException,
    n1: np.ndarray | BaseException,
    cellpose_sam: np.ndarray | BaseException,
    config: SelectorConfig,
    calibration_median_d32: float,
) -> tuple[np.ndarray | BaseException, dict]:
    """Apply the frozen ordered selector; every inference/feature failure closes to N1."""

    if isinstance(n1, BaseException):
        return n1, {"arm": "n1", "failed_closed": True, "reason": "n1-inference-failure"}
    try:
        if isinstance(n5, BaseException) or isinstance(cellpose_sam, BaseException):
            raise RuntimeError("required arm inference failed")
        repaired, repair_support = consensus_repair(
            n5, cellpose_sam, containment_threshold=config.containment_threshold
        )
        arms = (("repaired_n5", repaired), ("raw_n5", n5))
        references = (("n1", n1), ("cellpose_sam", cellpose_sam))
        feature_rows = {}
        for arm_name, arm in arms:
            feature_rows[arm_name] = {
                name: truth_free_features(arm, reference) for name, reference in references
            }
            if any(
                not np.isfinite(list(row.values())).all()
                for row in feature_rows[arm_name].values()
            ):
                raise ValueError("selector feature is non-finite")
            if any(_eligible(row, config) for row in feature_rows[arm_name].values()):
                return arm, {
                    "arm": arm_name,
                    "failed_closed": False,
                    "repair_support": repair_support,
                    "features": feature_rows,
                }
        n1_distance = abs(predicted_d32(n1) - calibration_median_d32)
        cellpose_distance = abs(predicted_d32(cellpose_sam) - calibration_median_d32)
        if n1_distance <= cellpose_distance:
            selected_name, selected = "n1", n1
        else:
            selected_name, selected = "cellpose_sam", cellpose_sam
        return selected, {
            "arm": selected_name,
            "failed_closed": False,
            "repair_support": repair_support,
            "features": feature_rows,
        }
    except Exception as error:
        return n1, {
            "arm": "n1",
            "failed_closed": True,
            "reason": f"{type(error).__name__}: {error}",
        }


def _calibration_clauses(candidate: Mapping, n1: Mapping, cellpose: Mapping) -> dict[str, bool]:
    stronger = max(float(n1["mean_ap"]), float(cellpose["mean_ap"]))
    clauses = {
        "ap_strictly_over_stronger_plus_0_03": float(candidate["mean_ap"]) > stronger + CALIBRATION_MARGIN,
        "exact_boundary_not_worse_than_both": float(candidate["mean_exact_boundary_fscore"])
        >= max(float(n1["mean_exact_boundary_fscore"]), float(cellpose["mean_exact_boundary_fscore"])),
        "d32_not_worse_than_both": float(candidate["mean_d32_relative_error"])
        <= min(float(n1["mean_d32_relative_error"]), float(cellpose["mean_d32_relative_error"])),
        "bsd_not_worse_than_both": float(candidate["mean_bsd_wasserstein"])
        <= min(float(n1["mean_bsd_wasserstein"]), float(cellpose["mean_bsd_wasserstein"])),
        "fine_merges_not_worse_than_both": float(candidate["fine_froth_mean_merges"])
        <= min(float(n1["fine_froth_mean_merges"]), float(cellpose["fine_froth_mean_merges"])),
        "coarse_splits_not_worse_than_both": float(candidate["coarse_froth_mean_splits"])
        <= min(float(n1["coarse_froth_mean_splits"]), float(cellpose["coarse_froth_mean_splits"])),
    }
    for name, comparator in (("n1", n1), ("cellpose_sam", cellpose)):
        clauses[f"condition_floor_against_{name}"] = all(
            float(candidate["condition_mean_ap"][condition])
            - float(comparator["condition_mean_ap"][condition])
            >= CONDITION_FLOOR
            for condition in candidate["condition_mean_ap"]
        )
    return clauses


def calibrate_selector(
    arms: Mapping[str, Sequence[np.ndarray | BaseException]],
    surface: Mapping[str, np.ndarray],
    *,
    scorer: Callable[[Sequence[np.ndarray | BaseException], Mapping[str, np.ndarray]], list[dict]],
) -> dict:
    """Run the frozen grid once and return an eligible selector or a null result."""

    if set(arms) != {"n5", "n1", "cellpose_sam"}:
        raise ValueError("calibration requires exactly frozen N5, N1, and Cellpose-SAM arms")
    count = len(surface["labels"])
    if count != 64 or any(len(values) != count for values in arms.values()):
        raise ValueError("N7 calibration requires all 64 working calibration cases")
    comparator_rows = {
        name: scorer(arms[name], surface) for name in ("n1", "cellpose_sam")
    }
    summaries = {
        name: aggregate_rows(rows, split="calibration") for name, rows in comparator_rows.items()
    }
    median = native_calibration_median(arms["n1"], arms["cellpose_sam"])
    best = None
    evidence = []
    for config in calibration_grid():
        selections = [
            select_case(
                n5=arms["n5"][index],
                n1=arms["n1"][index],
                cellpose_sam=arms["cellpose_sam"][index],
                config=config,
                calibration_median_d32=median,
            )
            for index in range(count)
        ]
        selected = [item[0] for item in selections]
        decisions = [item[1] for item in selections]
        candidate_rows = scorer(selected, surface)
        candidate = aggregate_rows(candidate_rows, split="calibration")
        clauses = _calibration_clauses(candidate, summaries["n1"], summaries["cellpose_sam"])
        row = {
            "configuration": config.as_dict(),
            "mean_ap": candidate["mean_ap"],
            "clauses": clauses,
            "candidate_summary": {key: value for key, value in candidate.items() if key != "rows"},
            "candidate_rows": candidate_rows,
            "selector_decisions": decisions,
        }
        evidence.append(row)
        if all(clauses.values()) and (best is None or candidate["mean_ap"] > best["mean_ap"]):
            best = {**row, "calibration_median_d32": median}
    return {
        "schema": "frothseg.morph-affinity-calibration/v1",
        "passed": best is not None,
        "selected": best,
        "comparators": {
            name: {key: value for key, value in summary.items() if key != "rows"}
            for name, summary in summaries.items()
        },
        "comparator_rows": comparator_rows,
        "grid_size": len(evidence),
        "grid": evidence,
    }
