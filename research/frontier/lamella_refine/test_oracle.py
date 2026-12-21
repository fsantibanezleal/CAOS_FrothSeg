from __future__ import annotations

import json
from pathlib import Path

import pytest

from . import oracle


RESULT = Path(__file__).with_name("MECHANISM_RESULT.json")


def test_failed_mechanism_is_immutably_retained_without_authorizing_cuda(tmp_path, monkeypatch) -> None:
    (tmp_path / "confirmation-g3.seal.json").write_text(
        json.dumps({"state": "sealed-unspent"}), encoding="utf-8"
    )
    monkeypatch.setattr(
        oracle,
        "verify_sealed_surface",
        lambda output: {"seal": {"comparators": {"n1": {"hash": "n"}, "cellpose_sam": {"hash": "c"}}}},
    )
    monkeypatch.setattr(oracle, "_n3_code_hashes", lambda: {"oracle.py": "a" * 64})
    retained = oracle._record_negative(
        tmp_path,
        {
            "schema": "frothseg.lamella-refine-mechanism-oracle/v1",
            "admission": {"passed": False, "clauses": {"ap": False}},
        },
    )
    assert retained["state"] == "negative-mechanism"
    assert (tmp_path / oracle.NEGATIVE_RESULT).is_file()
    assert (tmp_path / oracle.NEGATIVE_RESULT_SEAL).is_file()
    assert not (tmp_path / "oracle-evidence.seal.json").exists()
    with pytest.raises(RuntimeError, match="already frozen"):
        oracle._record_negative(tmp_path, retained)


def test_passed_mechanism_cannot_be_mislabeled_as_negative(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="passed oracle"):
        oracle._record_negative(tmp_path, {"admission": {"passed": True}})


def test_compact_mechanism_result_preserves_the_failed_gate_and_closed_surfaces() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    assert result["state"] == "negative-mechanism"
    assert result["admission"]["ap_delta"] == 0.07387500000000002
    assert result["admission"]["exact_boundary_delta"] == -0.002762500000000112
    assert result["admission"]["clauses"] == {
        "ap_headroom_over_0_03744": True,
        "exact_boundary_gain_at_least_0_05": False,
        "fine_merges_improve": True,
        "coarse_splits_improve": True,
    }
    assert result["protected_surfaces"] == {
        "cuda_initialized": False,
        "trained": False,
        "test_read": False,
        "reserve_read": False,
        "confirmation_state": "sealed-unspent",
        "confirmation_opened": False,
    }
