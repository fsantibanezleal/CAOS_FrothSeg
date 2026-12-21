from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.frontier.lamella_refine.protocol import atomic_write_json

from . import evaluator, protocol


def _exercise_post_burn_failure(tmp_path: Path, monkeypatch) -> dict:
    policy = protocol.StoragePolicy.testing(tmp_path)
    monkeypatch.setattr(
        evaluator.StoragePolicy, "production", classmethod(lambda cls: policy)
    )
    monkeypatch.setattr(evaluator, "burn_surface", lambda *_args, **_kwargs: "capability")
    names = protocol._names("development")
    archive_sha = "a" * 64
    manifest_sha = "b" * 64
    state = {
        "seal": {
            "state": "spent", "access_claimed": False,
            "archive_sha256": archive_sha, "manifest_sha256": manifest_sha,
        }
    }

    def failed_open(*_args, **_kwargs):
        receipt = {
            "schema": "frothseg.morph-affinity-access/v1", "surface": "development",
            "state": "claimed", "archive_sha256": archive_sha,
            "capability_sha256": "c" * 64,
        }
        atomic_write_json(tmp_path / names["access"], receipt)
        state["seal"].update(
            access_claimed=True,
            access_receipt_sha256=protocol._sha256(tmp_path / names["access"]),
        )
        raise RuntimeError("injected decrypt failure")

    monkeypatch.setattr(evaluator, "open_surface", failed_open)
    monkeypatch.setattr(
        protocol, "verify_surface",
        lambda *_args, **_kwargs: {"seal": state["seal"], "manifest": {}},
    )
    with pytest.raises(RuntimeError, match="decrypt failure"):
        evaluator.run_development(tmp_path, identity=Path("owner-identity"))
    result_path = tmp_path / protocol.DEVELOPMENT_RESULT
    seal_path = tmp_path / protocol.DEVELOPMENT_SEAL
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["admission"] == {
        "passed": False, "verdict": "infrastructure-no-verdict"
    }
    assert state["seal"]["access_claimed"] and seal_path.is_file()
    with pytest.raises(RuntimeError, match="already frozen"):
        protocol.record_development(tmp_path, result)
    return result


def test_post_burn_failure_is_terminal_no_verdict_evidence(tmp_path: Path, monkeypatch) -> None:
    _exercise_post_burn_failure(tmp_path, monkeypatch)


def test_adversarial_post_burn_failure_is_terminal_no_verdict_evidence(
    tmp_path: Path, monkeypatch
) -> None:
    _exercise_post_burn_failure(tmp_path, monkeypatch)


def test_fabricated_or_partial_confirmation_pass_is_refused(tmp_path: Path, monkeypatch) -> None:
    names = protocol._names("confirmation")
    receipt = {
        "surface": "confirmation", "state": "claimed", "archive_sha256": "a" * 64,
    }
    atomic_write_json(tmp_path / names["access"], receipt)
    surface_seal = {
        "state": "spent", "access_claimed": True, "archive_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "access_receipt_sha256": protocol._sha256(tmp_path / names["access"]),
    }
    monkeypatch.setattr(
        evaluator, "verify_surface",
        lambda *_args, **_kwargs: {"seal": surface_seal, "manifest": {}},
    )
    with pytest.raises((RuntimeError, ValueError)):
        evaluator._write_confirmation_once(
            tmp_path,
            {
                "schema": "frothseg.morph-affinity-confirmation-result/v1",
                "admission": {"passed": True}, "arms": {},
                "access_sha256": protocol._sha256(tmp_path / names["access"]),
            },
        )
    (tmp_path / evaluator.CONFIRMATION_RESULT).write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="partial"):
        evaluator._write_confirmation_once(tmp_path, {})
