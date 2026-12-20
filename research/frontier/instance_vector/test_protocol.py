from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from research.frontier.lamella_refine.protocol import TestCrypto

from .protocol import (
    ACCESS_NAME,
    DEVELOPMENT_NAME,
    DEVELOPMENT_SEAL_NAME,
    SAMPLE_COUNT,
    IMAGE_SIZE,
    StoragePolicy,
    _sha256,
    _test_create_and_seal,
    atomic_write_json,
    burn_confirmation,
    confirmation_plan,
    open_confirmation,
    protected_key_sets,
    verify_sealed_surface,
)


def _materializer(rows, image_size):
    assert len(rows) == SAMPLE_COUNT and image_size == IMAGE_SIZE
    images = np.zeros((SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    labels = np.zeros((SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE), np.uint16)
    labels[:, 20:80, 20:80] = 1
    return images, labels


def _bindings():
    return {"n1": {"sha256": "1" * 64}, "cellpose_sam": {"sha256": "2" * 64}}


def test_generation4_plan_is_disjoint_from_every_protected_surface() -> None:
    rows = confirmation_plan()
    assert len(rows) == 256
    assert len({row["group_id"] for row in rows}) == 128
    protected = protected_key_sets()
    for key in ("sample_id", "group_id", "geometry_seed", "appearance_seed"):
        candidate = {row[key] for row in rows}
        assert all(candidate.isdisjoint(values[key]) for values in protected.values())


def test_seal_is_encrypted_and_single_use(tmp_path: Path) -> None:
    policy, crypto = StoragePolicy.testing(tmp_path), TestCrypto()
    manifest = _test_create_and_seal(tmp_path, policy=policy, crypto=crypto, materializer=_materializer, binding_resolver=_bindings)
    verified = verify_sealed_surface(tmp_path)
    assert manifest["sample_count"] == 256
    assert verified["seal"]["state"] == "sealed-unspent"
    assert (tmp_path / manifest["archive"]["path"]).read_bytes().startswith(b"TESTAGE1")
    development = {"schema": "test", "admission": {"passed": True}}
    atomic_write_json(tmp_path / DEVELOPMENT_NAME, development)
    atomic_write_json(tmp_path / DEVELOPMENT_SEAL_NAME, {"report_sha256": _sha256(tmp_path / DEVELOPMENT_NAME)})
    capability = burn_confirmation(tmp_path, identity=crypto.identity, crypto=crypto)
    assert verify_sealed_surface(tmp_path)["seal"]["state"] == "spent"
    arrays = open_confirmation(tmp_path, identity=crypto.identity, capability=capability, crypto=crypto)
    assert arrays["images"].shape == (256, 192, 192)
    assert json.loads((tmp_path / ACCESS_NAME).read_text())["state"] == "claimed"
    with pytest.raises(RuntimeError):
        open_confirmation(tmp_path, identity=crypto.identity, capability=capability, crypto=crypto)
    with pytest.raises(RuntimeError):
        burn_confirmation(tmp_path, identity=crypto.identity, crypto=crypto)


def test_ciphertext_or_manifest_mutation_is_refused(tmp_path: Path) -> None:
    policy, crypto = StoragePolicy.testing(tmp_path), TestCrypto()
    manifest = _test_create_and_seal(tmp_path, policy=policy, crypto=crypto, materializer=_materializer, binding_resolver=_bindings)
    archive = tmp_path / manifest["archive"]["path"]
    archive.write_bytes(archive.read_bytes() + b"tamper")
    with pytest.raises(RuntimeError, match="archive digest"):
        verify_sealed_surface(tmp_path)
