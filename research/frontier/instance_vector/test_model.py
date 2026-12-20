from __future__ import annotations

import numpy as np
import pytest

from .admission import admission, mechanism_admission, paired_group_bootstrap
from .model import (
    CALIBRATION_GRID,
    SEEDS,
    CandidateConfig,
    assert_resume_compatible,
    build_model,
    candidate_loss,
    decode_instances,
    training_targets,
)


def _labels() -> np.ndarray:
    labels = np.zeros((32, 32), np.uint16)
    labels[4:15, 4:15] = 1
    labels[16:29, 16:29] = 2
    return labels


def test_targets_encode_instance_ownership_and_signed_boundary() -> None:
    labels = _labels()
    targets = training_targets(labels)
    assert targets.shape == (5, 32, 32)
    assert targets.dtype == np.float32
    assert targets[0, 8, 8] == 1
    assert targets[1, 8, 4] > 0
    assert targets[1, 8, 14] < 0
    assert targets[2, 4, 8] > 0
    assert targets[3, 8, 8] > 0 and targets[3, 0, 0] < 0
    assert targets[4].max() == pytest.approx(1.0)


def test_exact_targets_decode_two_instances() -> None:
    labels = _labels()
    prediction = decode_instances(
        training_targets(labels),
        foreground_threshold=0.5,
        center_threshold=0.1,
        boundary_magnitude=0.1,
        min_center_distance=2,
        gradient_threshold=0.3,
        minimum_instance_size=5,
    )
    assert prediction.shape == labels.shape
    assert prediction.max() == 2


def test_network_and_loss_match_frozen_five_head_contract() -> None:
    torch = pytest.importorskip("torch")
    model = build_model()
    inputs = torch.zeros((2, 5, 32, 32))
    logits = model(inputs)
    assert logits.shape == (2, 5, 32, 32)
    truth = torch.from_numpy(np.stack([training_targets(_labels())] * 2))
    loss = candidate_loss(logits, truth)
    assert loss.ndim == 0 and torch.isfinite(loss) and float(loss.detach()) > 0


def test_candidate_contract_is_frozen_and_resume_uses_first_minimum() -> None:
    config = CandidateConfig(SEEDS[0])
    history = [
        {"epoch": 0, "train_loss": 2.0, "validation_loss": 1.0},
        {"epoch": 1, "train_loss": 1.0, "validation_loss": 1.0},
    ]
    stored = {
        "config": config.to_contract(),
        "dataset_sha256": "a" * 64,
        "base_hashes": ["b" * 64],
        "epoch": 1,
        "history": history,
        "best_epoch": 0,
    }
    assert_resume_compatible(stored, config=config, dataset_sha256="a" * 64, base_hashes=["b" * 64])
    with pytest.raises(RuntimeError):
        assert_resume_compatible({**stored, "best_epoch": 1}, config=config, dataset_sha256="a" * 64, base_hashes=["b" * 64])
    with pytest.raises(ValueError):
        CandidateConfig(SEEDS[0], epochs=99)
    assert set(config.to_contract()["calibration_grid"]) == set(CALIBRATION_GRID)


def _summary(ap, boundary=0.9, d32=0.1, bsd=1.0, merges=3.0, splits=2.0):
    return {
        "mean_ap": ap,
        "mean_exact_boundary_fscore": boundary,
        "mean_d32_relative_error": d32,
        "mean_bsd_wasserstein": bsd,
        "fine_froth_mean_merges": merges,
        "coarse_froth_mean_splits": splits,
    }


def test_mechanism_requires_every_preregistered_clause() -> None:
    baseline = _summary(0.5)
    oracle = _summary(0.56, boundary=0.9, d32=0.09, bsd=0.9, merges=2, splits=1)
    assert mechanism_admission(baseline, oracle)["passed"]
    for mutation in (
        {"mean_ap": 0.55},
        {"mean_exact_boundary_fscore": 0.89},
        {"mean_d32_relative_error": 0.11},
        {"mean_bsd_wasserstein": 1.1},
        {"fine_froth_mean_merges": 3.0},
        {"coarse_froth_mean_splits": 2.0},
    ):
        assert not mechanism_admission(baseline, {**oracle, **mutation})["passed"]


def _rows(ap: float):
    rows = []
    for condition in ("fine-froth", "coarse-froth"):
        for group in range(2):
            for appearance in range(2):
                rows.append(
                    {
                        "sample_id": f"{condition}-{group}-{appearance}",
                        "group_id": f"{condition}-{group}",
                        "condition_id": condition,
                        "appearance_index": appearance,
                        "ap": ap,
                        "boundary_fscore": 0.9,
                        "d32_relative_error": 0.1,
                        "bsd_wasserstein": 1.0,
                        "merges": 1.0,
                        "splits": 1.0,
                    }
                )
    return rows


def test_bootstrap_is_paired_deterministic_and_admission_requires_both_comparators() -> None:
    candidate, n1, cellpose = _rows(0.7), _rows(0.5), _rows(0.55)
    first = paired_group_bootstrap(candidate, cellpose, seed=2026122003, resamples=100)
    second = paired_group_bootstrap(candidate, cellpose, seed=2026122003, resamples=100)
    assert first == second and first["lower_95"] > 0
    verdict = admission({"candidate": candidate, "n1": n1, "cellpose_sam": cellpose}, split="validation")
    assert verdict["passed"]
    assert not admission({"candidate": _rows(0.56), "n1": n1, "cellpose_sam": cellpose}, split="validation")["passed"]
