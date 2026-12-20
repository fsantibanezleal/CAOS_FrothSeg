from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from . import evaluator
from .admission import FAILURE_BSD


def _truth() -> np.ndarray:
    labels = np.zeros((16, 16), dtype=np.uint16)
    labels[2:7, 2:7] = 1
    labels[9:14, 9:14] = 2
    return labels


def _metadata() -> dict:
    return {
        "sample_id": "case-a00",
        "group_id": "case",
        "condition_id": "fine-froth",
        "appearance_index": 0,
    }


def _surface(count: int = 2) -> dict[str, np.ndarray]:
    return {
        "images": np.zeros((count, 16, 16), dtype=np.uint8),
        "labels": np.stack([_truth()] * count),
        "sample_ids": np.asarray([f"case-{index}" for index in range(count)]),
        "group_ids": np.asarray([f"group-{index}" for index in range(count)]),
        "conditions": np.asarray(["fine-froth"] * count),
        "appearance_indices": np.asarray([index % 2 for index in range(count)]),
    }


def test_exact_prediction_uses_exact_pixel_boundary_contract() -> None:
    row = evaluator._score_one(_truth(), _truth(), _metadata())
    assert row["failed"] is False
    assert row["ap"] == 1.0
    assert row["boundary_fscore"] == 1.0
    assert row["boundary_tolerance_px"] == 1e-9


@pytest.mark.parametrize(
    "prediction",
    [
        np.zeros((16, 16), dtype=np.int32),
        np.full((16, 16), np.nan),
        np.full((16, 16), -1, dtype=np.int32),
        np.full((16, 16), 1.5),
        np.zeros((8, 8), dtype=np.int32),
    ],
)
def test_malformed_or_empty_prediction_uses_frozen_finite_penalty(prediction) -> None:
    row = evaluator._score_one(prediction, _truth(), _metadata())
    assert row["failed"] is True
    assert row["ap"] == 0.0
    assert row["nGt"] == 2 and row["fn"] == 2
    assert row["merges"] == 2 and row["splits"] == 2
    assert row["d32_relative_error"] == 1.0
    assert row["bsd_wasserstein"] == pytest.approx(FAILURE_BSD)


def test_batch_failure_is_retained_without_retry() -> None:
    calls = []

    def runner(start: int, stop: int):
        calls.append((start, stop))
        if start == 2:
            raise RuntimeError("injected inference failure")
        return [np.ones((2, 2), dtype=np.int32)] * (stop - start)

    predictions = evaluator._batch_predictions(5, batch_size=2, runner=runner)
    assert calls == [(0, 2), (2, 4), (4, 5)]
    assert len(predictions) == 5
    assert isinstance(predictions[2], RuntimeError) and predictions[2] is predictions[3]


def test_wrong_prediction_count_cannot_shrink_denominator() -> None:
    with pytest.raises(RuntimeError, match="prediction count"):
        evaluator._score_predictions([_truth()], _surface(2))


def test_per_case_exception_becomes_shared_failure_row() -> None:
    rows = evaluator._score_predictions([_truth(), RuntimeError("boom")], _surface(2))
    assert len(rows) == 2
    assert rows[0]["failed"] is False
    assert rows[1]["failed"] is True
    assert rows[1]["failure_class"] == "RuntimeError"
    assert rows[1]["failure_message"] == "boom"


def test_result_is_immutable_and_hash_sealed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(evaluator, "atomic_write_json", lambda path, document: path.write_text(
        __import__("json").dumps(document, sort_keys=True), encoding="utf-8"
    ))
    document = {"schema": "test/v1", "state": "negative-development"}
    retained = evaluator._write_result(tmp_path, "result.json", "result.seal.json", document)
    assert {key: retained[key] for key in document} == document
    assert retained["code_sha256"]["evaluator.py"]
    assert (tmp_path / "result.seal.json").is_file()
    assert evaluator._write_result(tmp_path, "result.json", "result.seal.json", document) == retained


def test_cellpose_batch_contract_is_exact_and_failures_are_not_retried() -> None:
    class Engine:
        device = type("Device", (), {"type": "cuda"})()

        def __init__(self):
            self.calls = 0

        def eval(self, images, **settings):
            self.calls += 1
            assert settings == {
                "batch_size": 8,
                "channel_axis": None,
                "normalize": True,
                "diameter": None,
                "flow_threshold": 0.4,
                "cellprob_threshold": 0.0,
                "min_size": 5,
            }
            if self.calls == 2:
                raise RuntimeError("batch failed")
            return [np.ones((16, 16), dtype=np.int32) for _ in images], [], None

    engine = Engine()
    predictions = evaluator._cellpose_predictions(
        np.zeros((17, 16, 16), dtype=np.uint8), loader=lambda: engine
    )
    assert engine.calls == 3
    assert len(predictions) == 17
    assert all(isinstance(value, RuntimeError) for value in predictions[8:16])


class _Policy:
    @classmethod
    def production(cls):
        return cls()

    def validate_output(self, output):
        return Path(output)


def _plain_json(path: Path, document: dict) -> None:
    path.write_text(__import__("json").dumps(document, sort_keys=True), encoding="utf-8")


def test_development_execution_failure_is_terminal_evidence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(evaluator, "StoragePolicy", _Policy)
    monkeypatch.setattr(evaluator, "verify_sealed_surface", lambda output: {})
    monkeypatch.setattr(evaluator, "_authenticated_candidate", lambda output: ({}, {}))
    monkeypatch.setattr(evaluator, "canonical_comparator_bindings", lambda: {})
    monkeypatch.setattr(
        evaluator,
        "_run_development",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("engine unavailable")),
    )
    monkeypatch.setattr(evaluator, "atomic_write_json", _plain_json)
    with pytest.raises(RuntimeError, match="engine unavailable"):
        evaluator.run_development(tmp_path)
    result = __import__("json").loads((tmp_path / evaluator.DEVELOPMENT_RESULT).read_text())
    assert result["state"] == "negative-infrastructure"
    assert evaluator.run_development(tmp_path)["state"] == "negative-infrastructure"


def test_post_burn_confirmation_failure_is_terminal_evidence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(evaluator, "StoragePolicy", _Policy)
    monkeypatch.setattr(
        evaluator,
        "burn_confirmation",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("crash after replace")),
    )
    monkeypatch.setattr(evaluator, "read_confirmation_state", lambda output: {"state": "spent"})
    monkeypatch.setattr(evaluator, "atomic_write_json", _plain_json)
    with pytest.raises(RuntimeError, match="crash after replace"):
        evaluator.run_confirmation(tmp_path, identity=tmp_path / "identity.txt")
    result = __import__("json").loads((tmp_path / evaluator.CONFIRMATION_RESULT).read_text())
    assert result["state"] == "negative-infrastructure"
    assert result["surface_access"] == "spent-unopened"


def test_development_claim_refuses_a_concurrent_evaluation(tmp_path: Path) -> None:
    with evaluator._exclusive_development_claim(tmp_path):
        with pytest.raises(RuntimeError, match="already running"):
            with evaluator._exclusive_development_claim(tmp_path):
                pass


def test_result_seal_recovers_after_document_only_crash(tmp_path: Path, monkeypatch) -> None:
    real_writer = evaluator.atomic_write_json
    calls = 0

    def fail_second(path, document):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected seal crash")
        return real_writer(path, document)

    monkeypatch.setattr(evaluator, "atomic_write_json", fail_second)
    document = {"schema": "test/v1", "state": "negative-development"}
    with pytest.raises(RuntimeError, match="seal crash"):
        evaluator._write_result(tmp_path, "result.json", "result.seal.json", document)
    assert (tmp_path / "result.json").is_file()
    assert not (tmp_path / "result.seal.json").exists()
    monkeypatch.setattr(evaluator, "atomic_write_json", real_writer)
    recovered = evaluator._load_existing_result(tmp_path, "result.json", "result.seal.json")
    assert recovered["state"] == "negative-development"
    assert (tmp_path / "result.seal.json").is_file()


def test_authenticated_candidate_rejects_decoder_drift(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(evaluator, "canonical_candidate_binding", lambda output: {"method": "lamella_refine"})
    identity = {"resume_history_sha256": "a" * 64, "calibration": {"threshold": 1}}
    identity_path = tmp_path / "candidate-identity.json"
    identity_path.write_text(__import__("json").dumps(identity), encoding="utf-8")
    report = {
        "state": "trained",
        "candidate_identity_sha256": evaluator._sha256(identity_path),
        "candidate_resume_history_sha256": "a" * 64,
        "calibration": {"configuration": {"threshold": 2}},
    }
    report_path = tmp_path / "training-run.json"
    report_path.write_text(__import__("json").dumps(report), encoding="utf-8")
    (tmp_path / "training-run.seal.json").write_text(
        __import__("json").dumps(
            {
                "report_sha256": evaluator._sha256(report_path),
                "training_code_sha256": evaluator._sha256(evaluator.Path(evaluator.__file__).with_name("training.py")),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="inconsistent"):
        evaluator._authenticated_candidate(tmp_path)

