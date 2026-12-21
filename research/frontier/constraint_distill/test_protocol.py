from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from . import protocol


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
        output.write_bytes(b"N9TEST" + bytes(value ^ 0x5A for value in plaintext))

    def decrypt(self, ciphertext: bytes, *, identity: Path) -> bytes:
        self._check()
        if Path(identity) != self.identity or not ciphertext.startswith(b"N9TEST"):
            raise RuntimeError("identity mismatch")
        return bytes(value ^ 0x5A for value in ciphertext[6:])

    def recipient_for_identity(self, identity: Path) -> str:
        self._check()
        if Path(identity) != self.identity:
            raise RuntimeError("identity mismatch")
        return self.recipient


def _materializer(rows, image_size):
    return (
        np.zeros((len(rows), image_size, image_size), np.uint8),
        np.zeros((len(rows), image_size, image_size), np.uint16),
    )


def _bindings(_output, _n8):
    return {"fixture": "bound"}


def test_adversarial_plans_are_fresh_complete_and_cross_disjoint() -> None:
    plans = {name: protocol.create_surface_plan(name) for name in protocol.SURFACES}
    proof = protocol.validate_plans(plans)
    assert proof["passed"] is True
    assert all(not proof["cross"][key] for key in protocol.KEYS)
    plans["confirmation"][0]["sample_id"] = plans["development"][0]["sample_id"]
    with pytest.raises(ValueError, match="overlaps"):
        protocol.validate_plans(plans)


def test_adversarial_surfaces_are_encrypted_distinct_and_hide_private_plan(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(protocol, "authorize_protected_design", lambda *_: {})
    monkeypatch.setattr(protocol, "verify_identity", lambda *_: {})
    cryptos = {
        "development": FixtureCrypto("development"),
        "confirmation": FixtureCrypto("confirmation"),
    }
    protocol._test_create_surfaces(
        tmp_path, tmp_path / "n8", policy=protocol.StoragePolicy.testing(tmp_path),
        cryptos=cryptos, materializer=_materializer, binding_resolver=_bindings,
    )
    verified = protocol.verify_all(tmp_path, tmp_path / "n8", binding_resolver=_bindings)
    assert {row["seal"]["recipient"] for row in verified.values()} == {
        "age1pytestdevelopment", "age1pytestconfirmation"
    }
    for surface in protocol.SURFACES:
        manifest = json.loads((tmp_path / protocol._names(surface)["manifest"]).read_text())
        text = json.dumps(manifest)
        assert "geometry_seed" not in text and "appearance_seed" not in text and '"spec"' not in text


def test_adversarial_burn_precedes_access_and_surface_cannot_reopen(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(protocol, "authorize_protected_design", lambda *_: {})
    monkeypatch.setattr(protocol, "verify_identity", lambda *_: {})
    cryptos = {
        "development": FixtureCrypto("development"),
        "confirmation": FixtureCrypto("confirmation"),
    }
    protocol._test_create_surfaces(
        tmp_path, tmp_path / "n8", policy=protocol.StoragePolicy.testing(tmp_path),
        cryptos=cryptos, materializer=_materializer, binding_resolver=_bindings,
    )
    capability = protocol.burn_surface(
        tmp_path, tmp_path / "n8", "development", identity=cryptos["development"].identity,
        crypto=cryptos["development"], binding_resolver=_bindings,
    )
    arrays = protocol.open_surface(
        tmp_path, tmp_path / "n8", "development", identity=cryptos["development"].identity,
        capability=capability, crypto=cryptos["development"], binding_resolver=_bindings,
    )
    assert arrays["images"].shape == (256, 192, 192)
    with pytest.raises(RuntimeError, match="already claimed"):
        protocol.open_surface(
            tmp_path, tmp_path / "n8", "development", identity=cryptos["development"].identity,
            capability=capability, crypto=cryptos["development"], binding_resolver=_bindings,
        )

