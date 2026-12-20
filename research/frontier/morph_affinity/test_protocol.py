from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from research.frontier.lamella_refine.admission import CANONICAL_CONDITIONS, aggregate_rows


from .protocol import (
    IMAGE_SIZE,
    SAMPLE_COUNT,
    StoragePolicy,
    _names,
    _test_burn_surface,
    _test_create_and_seal_surfaces,
    burn_surface,
    create_surface_plan,
    open_surface,
    record_calibration,
    validate_surface_plans,
    verify_all_surfaces,
    verify_surface,
)
from .selector import _calibration_clauses, calibration_grid


class FixtureCrypto:
    def __init__(self, tag: str):
        self.recipient = f"age1pytest{tag}"
        self.identity = Path(f"pytest-{tag}-identity")

    def _check(self):
        if "PYTEST_CURRENT_TEST" not in os.environ:
            raise RuntimeError("pytest only")

    def encrypt(self, plaintext: bytes, *, recipient: str, output: Path):
        self._check()
        if recipient != self.recipient:
            raise RuntimeError("recipient mismatch")
        output.write_bytes(b"N7TEST" + bytes(value ^ 0x5A for value in plaintext))

    def decrypt(self, ciphertext: bytes, *, identity: Path) -> bytes:
        self._check()
        if Path(identity) != self.identity or not ciphertext.startswith(b"N7TEST"):
            raise RuntimeError("identity mismatch")
        return bytes(value ^ 0x5A for value in ciphertext[6:])

    def recipient_for_identity(self, identity: Path) -> str:
        self._check()
        if Path(identity) != self.identity:
            raise RuntimeError("identity mismatch")
        return self.recipient


def _materializer(rows, image_size):
    images = np.zeros((len(rows), image_size, image_size), np.uint8)
    labels = np.zeros((len(rows), image_size, image_size), np.uint16)
    labels[:, 4:12, 4:12] = 1
    return images, labels


def _bindings(_n5_output):
    return {
        "n5": {"candidate_identity": {"sha256": "a" * 64}, "checkpoints": ["b"] * 3},
        "comparators": {"n1": {"sha256": "c" * 64}, "cellpose_sam": {"sha256": "d" * 64}},
        "execution_closure_sha256": {"candidate.py": "e" * 64},
        "runtime_environment": {"python": "pytest", "cuda_visible": {"available": False}},
    }


def _sealed(tmp_path: Path):
    policy = StoragePolicy.testing(tmp_path)
    cryptos = {"development": FixtureCrypto("dev"), "confirmation": FixtureCrypto("confirm")}
    _test_create_and_seal_surfaces(
        tmp_path, policy=policy, cryptos=cryptos, materializer=_materializer,
        binding_resolver=_bindings,
    )
    return cryptos


def _calibration_document():
    conditions = tuple(CANONICAL_CONDITIONS)

    def rows(ap, boundary, d32, bsd, merges, splits):
        return [
            {
                "sample_id": f"{condition}-g{group}-a{appearance}",
                "group_id": f"{condition}-g{group}", "condition_id": condition,
                "appearance_index": appearance, "failed": False, "ap": ap,
                "boundary_fscore": boundary, "d32_relative_error": d32,
                "bsd_wasserstein": bsd, "merges": merges, "splits": splits,
            }
            for condition in conditions for group in range(2) for appearance in (0, 1)
        ]

    candidate_rows = rows(0.7, 0.92, 0.08, 0.8, 1.0, 1.0)
    comparator_rows = rows(0.6, 0.90, 0.10, 1.0, 2.0, 2.0)
    candidate = aggregate_rows(candidate_rows, split="calibration")
    candidate.pop("rows")
    comparator = aggregate_rows(comparator_rows, split="calibration")
    comparator.pop("rows")
    comparators = {"n1": comparator, "cellpose_sam": comparator}
    grid = [
        {
            "configuration": config.as_dict(), "mean_ap": candidate["mean_ap"],
            "clauses": _calibration_clauses(candidate, comparator, comparator),
            "candidate_summary": candidate, "candidate_rows": candidate_rows,
            "selector_decisions": [{}] * 64,
        }
        for config in calibration_grid()
    ]
    return {
        "schema": "frothseg.morph-affinity-calibration/v1", "passed": True,
        "selected": {**grid[0], "calibration_median_d32": 1.0},
        "comparators": comparators,
        "comparator_rows": {"n1": comparator_rows, "cellpose_sam": comparator_rows},
        "grid_size": len(grid), "grid": grid,
        "working_surface": {
            "sample_ids": [f"cal-{index}" for index in range(64)],
            "split": "calibration", "cache_archive_sha256": "a" * 64,
            "working_contract_sha256": "b" * 64,
        },
    }


def _calibrated(root: Path):
    record_calibration(
        root, _calibration_document(),
        binding_resolver=_bindings,
    )


def test_dual_surfaces_are_independent_bound_and_overlap_free() -> None:
    plans = {name: create_surface_plan(name) for name in ("development", "confirmation")}
    proof = validate_surface_plans(plans)
    assert proof["passed"] and proof["generation6"] == "absent"
    assert all(not values for values in proof["cross_surface"].values())
    assert create_surface_plan("development") != create_surface_plan("development")


def test_public_custody_artifacts_cannot_reconstruct_surfaces(tmp_path: Path) -> None:
    _sealed(tmp_path)
    verified = verify_all_surfaces(tmp_path, binding_resolver=_bindings)
    assert verified["development"]["seal"]["recipient"] != verified["confirmation"]["seal"]["recipient"]
    manifest_text = (tmp_path / _names("development")["manifest"]).read_text(encoding="utf-8")
    assert "geometry_seed" not in manifest_text and "appearance_seed" not in manifest_text
    assert '"spec"' not in manifest_text and '"rows"' not in manifest_text
    archive = tmp_path / _names("development")["archive"]
    archive.write_bytes(archive.read_bytes() + b"tamper")
    with pytest.raises(RuntimeError, match="archive digest mismatch"):
        verify_surface(tmp_path, "development", binding_resolver=_bindings)


def test_same_recipient_is_refused(tmp_path: Path) -> None:
    same = FixtureCrypto("same")
    with pytest.raises(RuntimeError, match="distinct"):
        _test_create_and_seal_surfaces(
            tmp_path, policy=StoragePolicy.testing(tmp_path),
            cryptos={"development": same, "confirmation": same},
            materializer=_materializer, binding_resolver=_bindings,
        )


def test_wrong_identity_and_permanent_one_use(tmp_path: Path) -> None:
    cryptos = _sealed(tmp_path)
    _calibrated(tmp_path)
    crypto = cryptos["development"]
    with pytest.raises(RuntimeError, match="identity"):
        burn_surface(tmp_path, "development", identity=Path("wrong"), crypto=crypto, binding_resolver=_bindings)
    capability = burn_surface(
        tmp_path, "development", identity=crypto.identity, crypto=crypto, binding_resolver=_bindings
    )
    arrays = open_surface(
        tmp_path, "development", identity=crypto.identity, capability=capability,
        crypto=crypto, binding_resolver=_bindings,
    )
    assert arrays["images"].shape == (SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE)
    names = _names("development")
    (tmp_path / names["access"]).unlink()
    (tmp_path / names["lock"]).unlink()
    with pytest.raises(RuntimeError, match="already claimed"):
        open_surface(
            tmp_path, "development", identity=crypto.identity, capability=capability,
            crypto=crypto, binding_resolver=_bindings,
        )


def test_confirmation_burn_is_exclusive_and_single_use(tmp_path: Path) -> None:
    cryptos = _sealed(tmp_path)
    _calibrated(tmp_path)
    crypto = cryptos["development"]

    def attempt():
        try:
            burn_surface(
                tmp_path, "development", identity=crypto.identity, crypto=crypto,
                binding_resolver=_bindings,
            )
            return "winner"
        except RuntimeError:
            return "refused"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _index: attempt(), range(2)))
    assert results.count("winner") == 1

    other = tmp_path / "crash"
    cryptos = _sealed(other)
    _calibrated(other)
    crypto = cryptos["development"]
    with pytest.raises(RuntimeError, match="after-burn-claim"):
        _test_burn_surface(
            other, "development", identity=crypto.identity, crypto=crypto,
            binding_resolver=_bindings, crash_at="after_claim",
        )
    with pytest.raises(RuntimeError, match="already claimed"):
        burn_surface(
            other, "development", identity=crypto.identity, crypto=crypto,
            binding_resolver=_bindings,
        )


def test_execution_closure_and_environment_are_bound(tmp_path: Path) -> None:
    _sealed(tmp_path)
    manifest = tmp_path / _names("confirmation")["manifest"]
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["bindings"]["n5"]["candidate_identity"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest digest mismatch"):
        verify_surface(tmp_path, "confirmation", binding_resolver=_bindings)


def test_first_calibration_outcome_is_terminal_and_surface_bound(tmp_path: Path) -> None:
    _sealed(tmp_path)
    _calibrated(tmp_path)
    with pytest.raises(RuntimeError, match="already frozen"):
        record_calibration(tmp_path, _calibration_document(), binding_resolver=_bindings)
    archive = tmp_path / _names("confirmation")["archive"]
    archive.write_bytes(archive.read_bytes() + b"replacement")
    with pytest.raises(RuntimeError, match="identity changed|archive digest"):
        burn_surface(
            tmp_path, "development", identity=FixtureCrypto("dev").identity,
            crypto=FixtureCrypto("dev"), binding_resolver=_bindings,
        )


def test_adversarial_execution_closure_or_environment_mutation_is_refused(tmp_path: Path) -> None:
    _sealed(tmp_path)

    def mutated(_output):
        result = _bindings(_output)
        result["runtime_environment"] = {"python": "changed"}
        return result

    with pytest.raises(RuntimeError, match="binding mismatch"):
        verify_surface(tmp_path, "development", binding_resolver=mutated)


def test_adversarial_public_artifacts_disclose_no_reconstructible_plan(tmp_path: Path) -> None:
    _sealed(tmp_path)
    for surface in ("development", "confirmation"):
        names = _names(surface)
        public = (tmp_path / names["manifest"]).read_text() + (tmp_path / names["seal"]).read_text()
        assert "geometry_seed" not in public and "appearance_seed" not in public
        assert '"spec"' not in public and '"rows"' not in public


def test_adversarial_overlap_or_internal_plan_mutation_is_refused(tmp_path: Path) -> None:
    plans = {name: create_surface_plan(name) for name in ("development", "confirmation")}
    overlapping_seed = plans["development"][0]["geometry_seed"]
    for row in plans["confirmation"][:2]:
        row["geometry_seed"] = overlapping_seed
        row["spec"]["seed"] = overlapping_seed
    with pytest.raises(ValueError, match="overlaps"):
        validate_surface_plans(plans)


def test_adversarial_null_rerun_or_surface_replacement_is_refused(tmp_path: Path) -> None:
    _sealed(tmp_path)
    document = _calibration_document()
    for row in document["grid"]:
        row["candidate_rows"] = [dict(item, ap=0.0) for item in row["candidate_rows"]]
        summary = aggregate_rows(row["candidate_rows"], split="calibration")
        summary.pop("rows")
        row["candidate_summary"] = summary
        row["mean_ap"] = summary["mean_ap"]
        row["clauses"] = _calibration_clauses(
            summary, document["comparators"]["n1"], document["comparators"]["cellpose_sam"]
        )
    document["passed"], document["selected"] = False, None
    record_calibration(tmp_path, document, binding_resolver=_bindings)
    with pytest.raises(RuntimeError, match="null"):
        burn_surface(
            tmp_path, "development", identity=FixtureCrypto("dev").identity,
            crypto=FixtureCrypto("dev"), binding_resolver=_bindings,
        )
    with pytest.raises(RuntimeError, match="already frozen"):
        record_calibration(tmp_path, document, binding_resolver=_bindings)


def test_adversarial_concurrent_or_repeated_burn_is_refused(tmp_path: Path) -> None:
    cryptos = _sealed(tmp_path)
    _calibrated(tmp_path)
    crypto = cryptos["development"]
    capability = burn_surface(
        tmp_path, "development", identity=crypto.identity, crypto=crypto,
        binding_resolver=_bindings,
    )
    assert capability
    with pytest.raises(RuntimeError):
        burn_surface(
            tmp_path, "development", identity=crypto.identity, crypto=crypto,
            binding_resolver=_bindings,
        )


def test_fabricated_or_partial_development_pass_is_refused(tmp_path: Path, monkeypatch) -> None:
    from . import protocol

    names = _names("development")
    receipt = {"surface": "development", "state": "claimed", "archive_sha256": "a" * 64}
    from research.frontier.lamella_refine.protocol import atomic_write_json

    atomic_write_json(tmp_path / names["access"], receipt)
    surface_seal = {
        "state": "spent", "access_claimed": True, "archive_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "access_receipt_sha256": protocol._sha256(tmp_path / names["access"]),
    }
    monkeypatch.setattr(
        protocol, "verify_surface",
        lambda *_args, **_kwargs: {"seal": surface_seal, "manifest": {}},
    )
    with pytest.raises((RuntimeError, ValueError)):
        protocol.record_development(
            tmp_path,
            {
                "schema": "frothseg.morph-affinity-development-result/v1",
                "admission": {"passed": True}, "arms": {},
                "access_sha256": protocol._sha256(tmp_path / names["access"]),
            },
        )
    (tmp_path / protocol.DEVELOPMENT_RESULT).write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already frozen"):
        protocol.record_development(tmp_path, {})
