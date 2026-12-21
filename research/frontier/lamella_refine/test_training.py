from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pytest

from research.frontier.lamella_refine.model import CALIBRATION_GRID
from research.frontier.lamella_refine.model import _atomic_checkpoint_save
from research.frontier.lamella_refine.training import (
    FIELD_ARCHIVE,
    FIELD_MANIFEST,
    FIELD_RECEIPT,
    _atomic_npz,
    _best_epoch,
    _sentinel_passes,
    _split_indices,
    _negative_report,
    _seal_existing_terminal_report,
    _write_candidate_identity,
    _write_terminal_report,
    calibrate,
    load_frozen_fields,
    train_member,
)
from research.frontier.lamella_refine.working_data import _matrix_contract


def test_best_epoch_uses_first_minimum_and_recovery_history_order() -> None:
    history = [
        {"epoch": 0, "validation_loss": 3.0},
        {"epoch": 1, "validation_loss": 2.0},
        {"epoch": 2, "validation_loss": 2.0},
    ]
    assert _best_epoch(history) == 1
    with pytest.raises(ValueError, match="empty history"):
        _best_epoch([])


def test_split_contract_refuses_wrong_case_count() -> None:
    valid = {"splits": np.asarray(["train"] * 192 + ["validation"] * 64 + ["calibration"] * 64)}
    assert len(_split_indices(valid, "train")) == 192
    assert len(_split_indices(valid, "validation")) == 64
    with pytest.raises(RuntimeError, match="64 cases"):
        _split_indices({"splits": np.asarray(["validation"] * 63)}, "validation")


def test_calibration_uses_registered_cartesian_grid_and_first_tie(monkeypatch) -> None:
    import research.frontier.lamella_refine.training as training

    monkeypatch.setattr(
        training, "decode_oracle", lambda probability, **configuration: np.ones((2, 2), np.int32)
    )
    monkeypatch.setattr(training, "mask_ap", lambda prediction, truth: {"ap": 0.75})
    cache = {
        "splits": np.asarray(["calibration"] * 64),
        "group_ids": np.asarray([f"g{index // 2:02d}" for index in range(64)]),
        "labels": np.zeros((64, 2, 2), np.uint16),
    }
    report = calibrate(np.zeros((64, 5, 2, 2), np.float32), cache)
    assert report["mean_ap"] == 0.75
    assert report["n_groups"] == 32
    assert report["zero_instance_groups"] == 0
    assert report["grid_size"] == 216
    assert len(report["trace"]) == 216
    assert report["grid_index"] == 0
    assert len(report["trace_sha256"]) == 64
    assert len(report["selected_configuration_sha256"]) == 64
    assert report["configuration"] == {name: values[0] for name, values in CALIBRATION_GRID.items()}


@pytest.mark.parametrize(
    "calibration,expected",
    [
        ({"mean_ap": 0.50, "zero_instance_groups": 0}, True),
        ({"mean_ap": 0.499999, "zero_instance_groups": 0}, False),
        ({"mean_ap": 0.80, "zero_instance_groups": 1}, False),
    ],
)
def test_first_member_sentinel_is_exact(calibration, expected) -> None:
    assert _sentinel_passes(calibration) is expected


def test_atomic_field_archive_round_trip_uses_e_basetemp(tmp_path: Path) -> None:
    assert tmp_path.drive.upper() == "E:"
    path = tmp_path / "fields.npz"
    _atomic_npz(path, values=np.arange(12, dtype=np.float32).reshape(3, 4))
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["values"], np.arange(12, dtype=np.float32).reshape(3, 4))
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_epoch_bundle_crash_preserves_previous_recovery_state(tmp_path, monkeypatch) -> None:
    import torch
    import research.frontier.lamella_refine.model as model_module

    path = tmp_path / "epoch-bundle.pt"
    _atomic_checkpoint_save({"epoch": 3, "best_epoch": 2}, path)
    original = torch.load(path, map_location="cpu", weights_only=False)
    monkeypatch.setattr(
        model_module.os,
        "replace",
        lambda source, target: (_ for _ in ()).throw(RuntimeError("injected replace crash")),
    )
    with pytest.raises(RuntimeError, match="injected replace crash"):
        _atomic_checkpoint_save({"epoch": 4, "best_epoch": 4}, path)
    assert torch.load(path, map_location="cpu", weights_only=False) == original
    assert not list(tmp_path.glob("*.tmp"))


def _fake_cache() -> dict[str, np.ndarray]:
    splits = np.asarray(["train"] * 192 + ["validation"] * 64 + ["calibration"] * 64)
    count = len(splits)
    return {
        "images": np.zeros((count, 2, 2), np.uint8),
        "labels": np.zeros((count, 2, 2), np.uint16),
        "sample_ids": np.asarray([f"s{index}" for index in range(count)]),
        "splits": splits,
        "conditions": np.asarray(["mono-clean"] * count),
        "group_ids": np.asarray([f"g{index // 2}" for index in range(count)]),
        "appearance_indices": np.asarray([index % 2 for index in range(count)], np.int16),
    }


def test_working_field_surface_excludes_every_test_row() -> None:
    source, working = _matrix_contract()
    assert len(source) == 384 and any(sample.split == "test" for sample in source)
    assert len(working) == 320
    assert {sample.split for sample in working} == {"train", "validation", "calibration"}


def test_run_orders_real_smoke_before_first_member_and_stops_on_sentinel(tmp_path, monkeypatch) -> None:
    import torch
    import research.frontier.lamella_refine.training as training
    from research.frontier.lamella_refine.protocol import StoragePolicy

    events = []
    policy = StoragePolicy.testing(tmp_path)
    monkeypatch.setattr(StoragePolicy, "production", classmethod(lambda cls: policy))
    monkeypatch.setattr(training, "prepare_frozen_fields", lambda output: events.append("fields"))
    monkeypatch.setattr(
        training,
        "load_frozen_fields",
        lambda output: ({}, {"base_logits": np.zeros((320, 4, 2, 2), np.float32)}),
    )
    monkeypatch.setattr(training, "verify_working_cache", lambda output: ({}, _fake_cache()))
    monkeypatch.setattr(training, "cuda_smoke", lambda output: events.append("smoke") or {"passed": True})
    monkeypatch.setattr(training, "preflight_cuda", lambda output: torch.device("cpu"))
    monkeypatch.setattr(
        training,
        "train_member",
        lambda output, seed, resume: events.append(f"train-{seed}") or {"seed": seed},
    )
    monkeypatch.setattr(training, "load_member", lambda output, seed, device: (object(), {}))
    monkeypatch.setattr(
        training,
        "member_logits",
        lambda *args, **kwargs: np.zeros((64, 5, 2, 2), np.float32),
    )
    monkeypatch.setattr(
        training,
        "calibrate",
        lambda logits, cache: {"mean_ap": 0.49, "zero_instance_groups": 0},
    )
    report = training.run_training(tmp_path)
    assert events[:3] == ["fields", "smoke", f"train-{training.SEEDS[0]}"]
    assert not any(event == f"train-{seed}" for seed in training.SEEDS[1:] for event in events)
    assert report["state"] == "negative-sentinel"


def test_smoke_failure_is_atomically_retained_before_training(tmp_path, monkeypatch) -> None:
    import research.frontier.lamella_refine.training as training
    from research.frontier.lamella_refine.protocol import StoragePolicy

    policy = StoragePolicy.testing(tmp_path)
    monkeypatch.setattr(StoragePolicy, "production", classmethod(lambda cls: policy))
    monkeypatch.setattr(training, "prepare_frozen_fields", lambda output: None)
    monkeypatch.setattr(
        training,
        "load_frozen_fields",
        lambda output: ({}, {"base_logits": np.zeros((320, 4, 2, 2), np.float32)}),
    )
    monkeypatch.setattr(training, "verify_working_cache", lambda output: ({}, _fake_cache()))
    monkeypatch.setattr(
        training,
        "cuda_smoke",
        lambda output: (_ for _ in ()).throw(RuntimeError("injected smoke failure")),
    )
    with pytest.raises(RuntimeError, match="injected smoke failure"):
        training.run_training(tmp_path)
    report = __import__("json").loads((tmp_path / "training-run.json").read_text(encoding="utf-8"))
    assert report["state"] == "negative-infrastructure"
    assert report["stage"] == "cuda-smoke"
    assert report["test_or_reserve_read"] is False
    assert (tmp_path / "training-run.seal.json").is_file()
    with pytest.raises(RuntimeError, match="terminal result"):
        training.run_training(tmp_path)


def test_field_manifest_mutation_is_refused_before_array_load(tmp_path, monkeypatch) -> None:
    from research.frontier.lamella_refine.protocol import StoragePolicy

    policy = StoragePolicy.testing(tmp_path)
    monkeypatch.setattr(StoragePolicy, "production", classmethod(lambda cls: policy))
    archive = tmp_path / FIELD_ARCHIVE
    archive.write_bytes(b"not-an-npz")
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest = {"archive": {"path": FIELD_ARCHIVE, "sha256": archive_hash}}
    (tmp_path / FIELD_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / FIELD_RECEIPT).write_text(
        json.dumps(
            {
                "manifest_sha256": "0" * 64,
                "archive_sha256": archive_hash,
                "producer_sha256": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        load_frozen_fields(tmp_path)


def test_train_member_cannot_bypass_persisted_smoke_receipt(tmp_path, monkeypatch) -> None:
    import research.frontier.lamella_refine.training as training
    from research.frontier.lamella_refine.protocol import StoragePolicy

    policy = StoragePolicy.testing(tmp_path)
    monkeypatch.setattr(StoragePolicy, "production", classmethod(lambda cls: policy))
    manifest = {
        "archive": {"sha256": "a" * 64},
        "working_archive_sha256": "b" * 64,
        "working_manifest_sha256": "c" * 64,
        "working_producer_sha256": {},
        "producer_sha256": {},
        "base_member_hashes": ["d" * 64] * 3,
    }
    (tmp_path / FIELD_MANIFEST).write_text("{}", encoding="utf-8")
    (tmp_path / FIELD_RECEIPT).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        training,
        "load_frozen_fields",
        lambda output: (manifest, {"base_logits": np.zeros((320, 4, 2, 2), np.float32)}),
    )
    monkeypatch.setattr(
        training,
        "verify_cuda_smoke",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("missing smoke receipt")),
    )
    with pytest.raises(RuntimeError, match="missing smoke receipt"):
        train_member(tmp_path, seed=training.SEEDS[0])


def test_three_individual_calibrations_then_one_ensemble(tmp_path, monkeypatch) -> None:
    import torch
    import research.frontier.lamella_refine.training as training
    from research.frontier.lamella_refine.protocol import StoragePolicy

    policy = StoragePolicy.testing(tmp_path)
    monkeypatch.setattr(StoragePolicy, "production", classmethod(lambda cls: policy))
    monkeypatch.setattr(training, "prepare_frozen_fields", lambda output: None)
    monkeypatch.setattr(
        training,
        "load_frozen_fields",
        lambda output: ({}, {"base_logits": np.zeros((320, 4, 2, 2), np.float32)}),
    )
    monkeypatch.setattr(training, "verify_working_cache", lambda output: ({}, _fake_cache()))
    monkeypatch.setattr(training, "cuda_smoke", lambda output: {"passed": True})
    monkeypatch.setattr(training, "preflight_cuda", lambda output: torch.device("cpu"))
    monkeypatch.setattr(training, "train_member", lambda output, seed, resume: {"seed": seed})
    monkeypatch.setattr(
        training,
        "load_member",
        lambda output, seed, device: (training.SEEDS.index(seed) + 1, {}),
    )
    monkeypatch.setattr(
        training,
        "member_logits",
        lambda model, *args, **kwargs: np.full((64, 5, 2, 2), model, np.float32),
    )
    seen = []

    def fake_calibrate(logits, cache):
        seen.append(float(logits.mean()))
        return {"mean_ap": 0.60, "zero_instance_groups": 0}

    monkeypatch.setattr(training, "calibrate", fake_calibrate)
    monkeypatch.setattr(
        training,
        "_write_candidate_identity",
        lambda *args, **kwargs: {"resume_history_sha256": "r" * 64},
    )
    (tmp_path / "candidate-identity.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "fixture")
    report = training.run_training(tmp_path)
    assert seen == [1.0, 2.0, 3.0, 2.0]
    assert len(report["member_calibrations"]) == 3
    assert report["state"] == "trained"


@pytest.mark.parametrize(
    "error,expected_class",
    [
        (RuntimeError("non-finite LamellaRefine validation loss"), "RuntimeError"),
        (RuntimeError("checkpoint trajectory contract differs"), "RuntimeError"),
        (MemoryError("CUDA out of memory"), "MemoryError"),
    ],
)
def test_classified_terminal_negatives_are_sealed_on_e(tmp_path, error, expected_class) -> None:
    root = tmp_path / expected_class / hashlib.sha256(str(error).encode()).hexdigest()[:8]
    root.mkdir(parents=True)
    report = _negative_report(root, stage="injected", error=error, members=[])
    assert root.drive.upper() == "E:"
    assert report["error_class"] == expected_class
    assert (root / "training-run.seal.json").is_file()


def test_successful_training_identity_satisfies_canonical_candidate_contract(tmp_path) -> None:
    from research.frontier.lamella_refine.protocol import canonical_candidate_binding
    from research.frontier.lamella_refine.training import SEEDS

    reports = []
    for seed in SEEDS:
        member = tmp_path / "members" / f"seed-{seed}"
        member.mkdir(parents=True)
        (member / "epoch-bundle.pt").write_bytes(f"checkpoint-{seed}".encode())
        (member / "weights.npz").write_bytes(f"weights-{seed}".encode())
        (member / "run.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
        reports.append(
            {
                "weights": {"path": "weights.npz"},
                "history": [{"epoch": 0, "validation_loss": 1.0}],
                "best_epoch": 0,
            }
        )
    configuration = {name: values[0] for name, values in CALIBRATION_GRID.items()}
    identity = _write_candidate_identity(
        tmp_path,
        member_reports=reports,
        member_calibrations=[{"seed": seed, "calibration": {}} for seed in SEEDS],
        ensemble_calibration={"configuration": configuration},
    )
    binding = canonical_candidate_binding(tmp_path)
    assert binding["method"] == "lamella_refine"
    assert len(identity["selected_checkpoints"]) == 3
    assert (
        _write_candidate_identity(
            tmp_path,
            member_reports=reports,
            member_calibrations=[{"seed": seed, "calibration": {}} for seed in SEEDS],
            ensemble_calibration={"configuration": configuration},
        )
        == identity
    )


def test_partial_terminal_report_is_sealed_without_rewriting_result(tmp_path) -> None:
    identity_path = tmp_path / "candidate-identity.json"
    identity_path.write_text("{}", encoding="utf-8")
    identity_sha = hashlib.sha256(identity_path.read_bytes()).hexdigest()
    report = {
        "schema": "frothseg.lamella-refine-training/v1",
        "state": "trained",
        "members": [{}, {}, {}],
        "candidate_identity_sha256": identity_sha,
    }
    report_path = tmp_path / "training-run.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    original = report_path.read_bytes()
    assert _seal_existing_terminal_report(tmp_path) == report
    assert report_path.read_bytes() == original
    assert (tmp_path / "training-run.seal.json").is_file()
    with pytest.raises(RuntimeError, match="immutable terminal"):
        _write_terminal_report(tmp_path, report)
