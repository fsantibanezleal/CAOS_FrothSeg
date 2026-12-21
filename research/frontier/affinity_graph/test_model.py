from __future__ import annotations

import numpy as np
import pytest

from .admission import admission, mechanism_admission, paired_group_bootstrap
from .model import (
    SEEDS,
    CandidateConfig,
    assert_resume_compatible,
    build_model,
    candidate_loss,
    decode_instances,
    training_targets,
)


def _labels() -> np.ndarray:
    labels = np.zeros((20, 24), np.int32)
    labels[2:17, 2:11] = 1
    labels[2:17, 11:21] = 2
    labels[7:10, 6:9] = 0
    return labels


def test_exact_affinities_decode_touching_instances_exactly() -> None:
    labels = _labels()
    targets = training_targets(labels)
    decoded = decode_instances(
        targets,
        foreground_threshold=0.5,
        affinity_threshold=0.5,
        minimum_instance_size=5,
    )
    assert np.array_equal(decoded > 0, labels > 0)
    assert decoded[3, 10] != decoded[3, 11]
    assert len(np.unique(decoded[labels == 1])) == 1
    assert len(np.unique(decoded[labels == 2])) == 1
    assert targets[1, 3, 10] == 0
    assert targets[2, 3, 3] == 1


def test_model_loss_and_contract_are_three_head_and_frozen() -> None:
    import torch

    model = build_model()
    logits = model(torch.zeros((2, 5, 31, 35)))
    truth = torch.zeros((2, 3, 31, 35))
    loss = candidate_loss(logits, truth, config=CandidateConfig(SEEDS[0]))
    assert logits.shape == (2, 3, 31, 35)
    assert torch.isfinite(loss)
    with pytest.raises(ValueError):
        CandidateConfig(SEEDS[0], epochs=99)


def test_resume_requires_exact_trajectory_and_first_minimum() -> None:
    config = CandidateConfig(SEEDS[0])
    stored = {
        "config": config.to_contract(),
        "dataset_sha256": "dataset",
        "base_hashes": ["a", "b", "c"],
        "epoch": 2,
        "history": [
            {"epoch": 0, "validation_loss": 3.0},
            {"epoch": 1, "validation_loss": 2.0},
            {"epoch": 2, "validation_loss": 2.0},
        ],
        "best_epoch": 1,
    }
    assert_resume_compatible(
        stored, config=config, dataset_sha256="dataset", base_hashes=["a", "b", "c"]
    )
    with pytest.raises(RuntimeError):
        assert_resume_compatible(
            {**stored, "best_epoch": 2},
            config=config,
            dataset_sha256="dataset",
            base_hashes=["a", "b", "c"],
        )


def _summary(ap, boundary=0.9, d32=0.1, bsd=1.0, merges=3.0, splits=2.0):
    return {
        "mean_ap": ap,
        "mean_exact_boundary_fscore": boundary,
        "mean_d32_relative_error": d32,
        "mean_bsd_wasserstein": bsd,
        "fine_froth_mean_merges": merges,
        "coarse_froth_mean_splits": splits,
    }


def test_mechanism_requires_all_six_clauses() -> None:
    baseline = _summary(0.5)
    oracle = _summary(1.0, boundary=1.0, d32=0.0, bsd=0.0, merges=0.0, splits=0.0)
    assert mechanism_admission(baseline, oracle)["passed"]
    for key, value in {
        "mean_ap": 0.549,
        "mean_exact_boundary_fscore": 0.89,
        "mean_d32_relative_error": 0.11,
        "mean_bsd_wasserstein": 1.01,
        "fine_froth_mean_merges": 3.0,
        "coarse_froth_mean_splits": 2.0,
    }.items():
        changed = dict(oracle)
        changed[key] = value
        assert not mechanism_admission(baseline, changed)["passed"]


def _rows(ap: float) -> list[dict]:
    rows = []
    for condition in ("fine-froth", "coarse-froth"):
        for group in range(8):
            rows.append(
                {
                    "sample_id": f"{condition}-{group}",
                    "group_id": f"{condition}-g{group}",
                    "condition_id": condition,
                    "ap": ap,
                    "boundary_fscore": 0.95,
                    "d32_relative_error": 0.05,
                    "bsd_wasserstein": 0.2,
                    "merges": 0.0,
                    "splits": 0.0,
                    "failed": False,
                }
            )
    return rows


def test_bootstrap_is_paired_deterministic_and_admission_uses_both_comparators() -> None:
    candidate = _rows(0.8)
    n1 = _rows(0.6)
    cellpose = _rows(0.61)
    first = paired_group_bootstrap(candidate, n1, seed=2026123003, resamples=100)
    second = paired_group_bootstrap(candidate, n1, seed=2026123003, resamples=100)
    assert first == second
    assert admission(
        {"candidate": candidate, "n1": n1, "cellpose_sam": cellpose}, split="validation"
    )["passed"]
    bad = _rows(0.81)
    bad[0] = {**bad[0], "boundary_fscore": 0.0}
    assert not admission(
        {"candidate": bad, "n1": n1, "cellpose_sam": cellpose}, split="validation"
    )["passed"]
