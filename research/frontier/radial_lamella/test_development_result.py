from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "research" / "frontier" / "radial_lamella" / "DEVELOPMENT_RESULT.json"


def _result() -> dict:
    return json.loads(RESULT.read_text(encoding="utf-8"))


def test_completed_gpu_campaign_is_hash_bound_and_three_seeded() -> None:
    result = _result()
    protocol = ROOT / result["protocol"]["path"]

    assert hashlib.sha256(protocol.read_bytes()).hexdigest() == result["protocol"]["sha256"]
    assert [member["seed"] for member in result["members"]] == [20260725, 20260726, 20260727]
    assert all(member["epochs"] == 120 for member in result["members"])
    assert all(len(member["weights_sha256"]) == 64 for member in result["members"])


def test_development_null_keeps_every_protected_surface_closed() -> None:
    result = _result()

    assert result["verdict"] == "null-development"
    assert result["registered_gate"]["passed"] is False
    assert result["reserve_read"] is False
    assert result["confirmation"] == {
        "opened": False,
        "bootstrap_performed": False,
        "reason": "The fixed development gate failed, so the preregistered confirmation and reserve read are forbidden.",
    }
    assert result["development_comparison"]["candidate_mean_ap"] == 0.07490625
    assert result["development_comparison"]["reproduced_n1_mean_ap"] == 0.524


def test_adversarial_result_cannot_be_interpreted_as_admitted() -> None:
    result = _result()
    clauses = result["registered_gate"]["clauses"]

    assert clauses["mean_ap_margin"] is False
    assert clauses["no_condition_loses_over_0_05"] is False
    assert result["development_comparison"]["delta_mean_ap"] < 0
    assert result["published_test_context"]["comparability"].startswith("context only")


def test_adversarial_compact_record_preserves_external_receipt() -> None:
    receipt = _result()["full_report"]

    assert receipt["external_path"].startswith("$CAOS_TRAINING_ROOT/")
    assert receipt["bytes"] > 0
    assert len(receipt["sha256"]) == 64
