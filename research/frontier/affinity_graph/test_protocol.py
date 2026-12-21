from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from research.frontier.lamella_refine.protocol import TestCrypto, atomic_write_json

from .protocol import (
    ACCESS_LOCK,
    ACCESS_NAME,
    ARCHIVE_NAME,
    DEVELOPMENT_NAME,
    DEVELOPMENT_SEAL_NAME,
    SAMPLE_COUNT,
    IMAGE_SIZE,
    StoragePolicy,
    _sha256,
    _test_create_and_seal,
    burn_confirmation,
    confirmation_plan,
    open_confirmation,
    protected_key_sets,
    verify_sealed_surface,
)


def _materializer(rows, image_size):
    images = np.zeros((len(rows), image_size, image_size), np.uint8)
    labels = np.zeros((len(rows), image_size, image_size), np.uint16)
    labels[:, 8:20, 8:20] = 1
    return images, labels


def _bindings():
    return {"n1": {"sha256": "a" * 64}, "cellpose_sam": {"sha256": "b" * 64}}


def _sealed(tmp_path: Path):
    crypto = TestCrypto()
    policy = StoragePolicy.testing(tmp_path)
    _test_create_and_seal(
        tmp_path,
        policy=policy,
        crypto=crypto,
        materializer=_materializer,
        binding_resolver=_bindings,
    )
    return policy, crypto


def test_generation5_is_disjoint_from_all_prior_surfaces() -> None:
    rows = confirmation_plan()
    assert len(rows) == SAMPLE_COUNT
    candidate = {
        key: {row[key] for row in rows}
        for key in ("sample_id", "group_id", "geometry_seed", "appearance_seed")
    }
    protected = protected_key_sets()
    assert "confirmation_g3" in protected and "confirmation_g4" in protected
    for keys in protected.values():
        for key, values in candidate.items():
            assert not values.intersection(keys[key])


def test_seal_tamper_and_permanent_single_use(tmp_path: Path) -> None:
    _policy, crypto = _sealed(tmp_path)
    verified = verify_sealed_surface(tmp_path)
    assert verified["seal"]["state"] == "sealed-unspent"
    assert verified["manifest"]["encryption"]["plaintext_persisted"] is False
    development = {"admission": {"passed": True}}
    atomic_write_json(tmp_path / DEVELOPMENT_NAME, development)
    atomic_write_json(
        tmp_path / DEVELOPMENT_SEAL_NAME,
        {"report_sha256": _sha256(tmp_path / DEVELOPMENT_NAME)},
    )
    capability = burn_confirmation(tmp_path, identity=crypto.identity, crypto=crypto)
    arrays = open_confirmation(
        tmp_path, identity=crypto.identity, capability=capability, crypto=crypto
    )
    assert arrays["images"].shape == (SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE)
    assert (tmp_path / ACCESS_NAME).is_file() and (tmp_path / ACCESS_LOCK).is_file()
    (tmp_path / ACCESS_NAME).unlink()
    (tmp_path / ACCESS_LOCK).unlink()
    with pytest.raises(RuntimeError, match="already claimed"):
        open_confirmation(
            tmp_path, identity=crypto.identity, capability=capability, crypto=crypto
        )


def test_ciphertext_or_manifest_mutation_is_refused(tmp_path: Path) -> None:
    _sealed(tmp_path)
    archive = tmp_path / ARCHIVE_NAME
    original = archive.read_bytes()
    archive.write_bytes(original + b"tamper")
    with pytest.raises(RuntimeError, match="archive digest mismatch"):
        verify_sealed_surface(tmp_path)


def test_wrong_identity_cannot_burn(tmp_path: Path) -> None:
    _policy, crypto = _sealed(tmp_path)
    atomic_write_json(tmp_path / DEVELOPMENT_NAME, {"admission": {"passed": True}})
    atomic_write_json(
        tmp_path / DEVELOPMENT_SEAL_NAME,
        {"report_sha256": _sha256(tmp_path / DEVELOPMENT_NAME)},
    )
    with pytest.raises(RuntimeError):
        burn_confirmation(tmp_path, identity=Path("wrong"), crypto=crypto)
