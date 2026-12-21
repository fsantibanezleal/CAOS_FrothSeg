from __future__ import annotations

import numpy as np

from .features import ARM_NAMES
from .router import TARGET_NAMES, RouterConfig, cross_fit_router, group_folds, select_arm


def test_adversarial_group_folds_are_deterministic_and_never_split_a_group() -> None:
    groups = [f"group-{index // 2}" for index in range(40)]
    first = group_folds(groups, 3)
    second = group_folds(groups, 3)
    assert np.array_equal(first, second)
    for group in set(groups):
        assert len(set(first[np.asarray(groups) == group].tolist())) == 1


def test_adversarial_selection_is_unanimous_and_fails_closed_to_n1() -> None:
    predictions = np.zeros((3, len(ARM_NAMES), len(TARGET_NAMES)), dtype=np.float64)
    predictions[:, :, 0] = np.asarray([0.1, 0.9, 0.2])
    selected, evidence = select_arm(predictions)
    assert selected == 1
    assert evidence["arm"] == "cellpose_sam"
    predictions[2, :, 0] = np.asarray([0.9, 0.1, 0.2])
    selected, evidence = select_arm(predictions)
    assert selected == 0
    assert evidence == {
        "arm": "n1",
        "failed_closed": True,
        "reason": "ensemble-disagreement",
    }
    selected, evidence = select_arm(predictions, feature_valid=False)
    assert selected == 0
    assert evidence["reason"] == "invalid-feature-or-output"


def test_adversarial_cross_fit_is_seed_deterministic_and_group_disjoint() -> None:
    rng = np.random.default_rng(20270108)
    features = rng.normal(size=(24, 9))
    targets = rng.uniform(size=(24, len(ARM_NAMES), len(TARGET_NAMES)))
    groups = [f"g-{index // 2}" for index in range(24)]
    config = RouterConfig(hidden_width=8, epochs=2, folds=2)
    first = cross_fit_router(features, targets, groups, config=config)
    second = cross_fit_router(features, targets, groups, config=config)
    assert np.array_equal(first["selected_arm_indices"], second["selected_arm_indices"])
    assert np.allclose(first["member_predictions"], second["member_predictions"], atol=0.0)
    assert all(not row["overlap"] for row in first["fold_audit"])
    for row in first["fold_audit"]:
        assert not set(row["training_groups"]) & set(row["evaluation_groups"])
