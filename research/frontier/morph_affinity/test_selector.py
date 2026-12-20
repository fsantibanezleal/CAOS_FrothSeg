from __future__ import annotations

import numpy as np
import pytest

from .selector import (
    SelectorConfig,
    _calibration_clauses,
    calibration_grid,
    consensus_repair,
    foreground_iou,
    instance_count,
    predicted_d32,
    select_case,
)

CONFIG = SelectorConfig(0.50, 0.30, 0.20, 0.80, 0.50)


def test_repair_merges_fragments_without_adding_pixels() -> None:
    n5 = np.zeros((12, 12), np.int32)
    n5[2:6, 2:5] = 1
    n5[2:6, 6:9] = 2
    n5[8:10, 8:10] = 3
    cellpose = np.zeros_like(n5)
    cellpose[1:7, 1:10] = 8
    repaired, support = consensus_repair(n5, cellpose, containment_threshold=0.90)
    assert instance_count(repaired) == instance_count(n5) - 1
    assert np.array_equal(repaired > 0, n5 > 0)
    assert support == 1.0


def test_empty_mask_and_failure_contract_is_exact() -> None:
    empty = np.zeros((5, 5), np.int32)
    nonempty = empty.copy()
    nonempty[2, 2] = 1
    assert instance_count(empty) == 0
    assert predicted_d32(empty) == 0.0
    assert foreground_iou(empty, empty) == 1.0
    assert foreground_iou(empty, nonempty) == 0.0


def test_selector_order_median_tie_and_fail_close() -> None:
    n1 = np.zeros((10, 10), np.int32)
    n1[2:5, 2:5] = 1
    selected, decision = select_case(
        n5=n1.copy(), n1=n1, cellpose_sam=n1.copy(), config=CONFIG,
        calibration_median_d32=predicted_d32(n1),
    )
    assert decision["arm"] == "repaired_n5" and np.array_equal(selected, n1)
    raw = np.zeros_like(n1)
    raw[1:9, 1:9] = 1
    strict = SelectorConfig(0.90, 0.05, 0.02, 0.95, 0.90)
    selected, decision = select_case(
        n5=raw, n1=n1, cellpose_sam=n1.copy(), config=strict,
        calibration_median_d32=predicted_d32(n1),
    )
    assert decision["arm"] == "n1" and np.array_equal(selected, n1)
    selected, decision = select_case(
        n5=RuntimeError("n5 failed"), n1=n1, cellpose_sam=n1.copy(), config=CONFIG,
        calibration_median_d32=0.0,
    )
    assert decision["failed_closed"] and decision["arm"] == "n1"
    assert np.array_equal(selected, n1)


def test_raw_n5_and_cellpose_native_fallback_are_reachable(monkeypatch) -> None:
    n1 = np.full((3, 3), 1, np.int32)
    raw = np.full((3, 3), 2, np.int32)
    repaired = np.full((3, 3), 3, np.int32)
    cellpose = np.full((3, 3), 4, np.int32)
    monkeypatch.setattr(
        "research.frontier.morph_affinity.selector.consensus_repair",
        lambda *_args, **_kwargs: (repaired, 1.0),
    )

    def features(candidate, _reference):
        eligible = int(candidate[0, 0]) == 2
        return {
            "count_ratio": 0.0 if eligible else 1.0,
            "d32_ratio": 0.0 if eligible else 1.0,
            "support_iou": 1.0 if eligible else 0.0,
            "containment_support": 1.0 if eligible else 0.0,
        }

    monkeypatch.setattr(
        "research.frontier.morph_affinity.selector.truth_free_features", features
    )
    selected, decision = select_case(
        n5=raw, n1=n1, cellpose_sam=cellpose, config=CONFIG,
        calibration_median_d32=5.0,
    )
    assert decision["arm"] == "raw_n5" and np.array_equal(selected, raw)

    monkeypatch.setattr(
        "research.frontier.morph_affinity.selector.truth_free_features",
        lambda *_args: {
            "count_ratio": 1.0, "d32_ratio": 1.0,
            "support_iou": 0.0, "containment_support": 0.0,
        },
    )
    monkeypatch.setattr(
        "research.frontier.morph_affinity.selector.predicted_d32",
        lambda labels: {1: 1.0, 4: 5.0}.get(int(labels[0, 0]), 3.0),
    )
    selected, decision = select_case(
        n5=raw, n1=n1, cellpose_sam=cellpose, config=CONFIG,
        calibration_median_d32=5.0,
    )
    assert decision["arm"] == "cellpose_sam" and np.array_equal(selected, cellpose)


def test_adversarial_repair_cannot_add_remove_or_reassign_foreground() -> None:
    n5 = np.zeros((8, 8), np.int32)
    n5[1:3, 1:3] = 4
    n5[5:7, 5:7] = 9
    cellpose = np.zeros_like(n5)
    cellpose[0:4, 0:4] = 2
    cellpose[3:5, 3:5] = 7
    repaired, _ = consensus_repair(n5, cellpose, containment_threshold=0.90)
    assert np.array_equal(repaired > 0, n5 > 0)
    assert np.all(repaired[n5 == 9] == 9)


def test_association_overlap_tie_uses_smallest_reference_label() -> None:
    n5 = np.zeros((4, 6), np.int32)
    n5[1:3, 0:2] = 1
    n5[1:3, 3:5] = 2
    cellpose = np.zeros_like(n5)
    cellpose[1, 0:2] = 3
    cellpose[2, 0:2] = 7
    cellpose[1:3, 3:5] = 3
    repaired, _ = consensus_repair(n5, cellpose, containment_threshold=0.50)
    assert np.unique(repaired[repaired > 0]).tolist() == [1]


def test_adversarial_selector_errors_and_nonfinite_features_fail_closed(monkeypatch) -> None:
    n1 = np.zeros((6, 6), np.int32)
    n1[2:4, 2:4] = 1
    monkeypatch.setattr(
        "research.frontier.morph_affinity.selector.truth_free_features",
        lambda *_args: {
            "count_ratio": float("nan"), "d32_ratio": 0.0,
            "support_iou": 1.0, "containment_support": 1.0,
        },
    )
    selected, decision = select_case(
        n5=n1, n1=n1, cellpose_sam=n1, config=CONFIG,
        calibration_median_d32=predicted_d32(n1),
    )
    assert decision["failed_closed"] and decision["arm"] == "n1"
    assert np.array_equal(selected, n1)


def test_adversarial_empty_malformed_or_nonfinite_output_is_retained() -> None:
    empty = np.zeros((4, 4), np.int32)
    with pytest.raises(ValueError, match="two-dimensional"):
        instance_count(np.zeros((2, 2, 2), np.int32))
    selected, decision = select_case(
        n5=ValueError("malformed"), n1=empty, cellpose_sam=empty,
        config=CONFIG, calibration_median_d32=0.0,
    )
    assert decision["failed_closed"] and selected is not None


def _summary(ap: float, *, boundary=0.9, d32=0.1, bsd=1.0, merges=2.0, splits=2.0):
    return {
        "mean_ap": ap, "mean_exact_boundary_fscore": boundary,
        "mean_d32_relative_error": d32, "mean_bsd_wasserstein": bsd,
        "fine_froth_mean_merges": merges, "coarse_froth_mean_splits": splits,
        "condition_mean_ap": {"fine-froth": ap, "coarse-froth": ap},
    }


def test_grid_and_calibration_eligibility_constraints_are_frozen() -> None:
    assert len(calibration_grid()) == 3 * 4 * 4 * 3 * 3
    candidate = _summary(0.64, boundary=0.91, d32=0.08, bsd=0.8, merges=1, splits=1)
    n1, cellpose = _summary(0.60), _summary(0.59)
    assert all(_calibration_clauses(candidate, n1, cellpose).values())
    at_margin = _summary(0.63, boundary=0.91, d32=0.08, bsd=0.8, merges=1, splits=1)
    assert not _calibration_clauses(at_margin, n1, cellpose)["ap_strictly_over_stronger_plus_0_03"]
    with pytest.raises(ValueError, match="outside"):
        SelectorConfig.from_mapping({**CONFIG.as_dict(), "count_ratio_threshold": 0.11})
