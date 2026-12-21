"""Materialize and seal the N5 working-only train, validation, and calibration cache."""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from fslab.datasets import learned_dataset_matrix  # noqa: E402
from fslab.learning.data_cache import materialize  # noqa: E402
from research.frontier.lamella_refine.working_data import (  # noqa: E402
    SOURCE_CONTRACT_SHA256,
    WORKING_CONTRACT_SHA256,
)

from .protocol import StoragePolicy, atomic_write_json  # noqa: E402

ARCHIVE_NAME = "working-learned-v2-192.npz"
MANIFEST_NAME = "working-learned-v2-192.json"
RECEIPT_NAME = "working-learned-v2-192.seal.json"
WORKING_SPLITS = ("train", "validation", "calibration")
EXPECTED_COUNTS = {"train": 192, "validation": 64, "calibration": 64}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(matrix) -> list[dict]:
    return [
        {
            "sample_id": sample.record.sample_id,
            "group_id": sample.record.group_id,
            "split": sample.split,
            "condition_id": sample.condition_id,
            "appearance_index": int(sample.appearance_index),
            "spec": asdict(sample.spec),
        }
        for sample in matrix
    ]


def _digest(matrix) -> str:
    payload = json.dumps(_rows(matrix), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def matrix_contract():
    source = learned_dataset_matrix(image_size=192, appearance_variants=2)
    working = [sample for sample in source if sample.split in WORKING_SPLITS]
    if len(source) != 384 or _digest(source) != SOURCE_CONTRACT_SHA256:
        raise RuntimeError("learned-v2 source contract changed")
    if len(working) != 320 or _digest(working) != WORKING_CONTRACT_SHA256:
        raise RuntimeError("learned-v2 working contract changed")
    return working


def _atomic_npz(path: Path, **arrays) -> None:
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        temporary.write_bytes(stream.getvalue())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_working_cache(output: Path) -> dict:
    output = StoragePolicy.production().validate_output(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / RECEIPT_NAME).is_file():
        return verify_working_cache(output)[0]
    if (output / ARCHIVE_NAME).exists() or (output / MANIFEST_NAME).exists():
        raise RuntimeError("partial N5 working cache already exists")
    working = matrix_contract()
    images, labels = materialize(working, 192)
    _atomic_npz(
        output / ARCHIVE_NAME,
        images=images,
        labels=labels,
        sample_ids=np.asarray([sample.record.sample_id for sample in working]),
        splits=np.asarray([sample.split for sample in working]),
        conditions=np.asarray([sample.condition_id for sample in working]),
        group_ids=np.asarray([sample.record.group_id for sample in working]),
        appearance_indices=np.asarray([sample.appearance_index for sample in working], np.int16),
    )
    manifest = {
        "schema": "frothseg.affinity-graph-working-cache/v1",
        "source_contract_sha256": SOURCE_CONTRACT_SHA256,
        "working_contract_sha256": WORKING_CONTRACT_SHA256,
        "split_counts": EXPECTED_COUNTS,
        "sample_count": 320,
        "image_size": 192,
        "archive": {
            "path": ARCHIVE_NAME,
            "bytes": (output / ARCHIVE_NAME).stat().st_size,
            "sha256": _sha256(output / ARCHIVE_NAME),
        },
        "test_pixels_materialized": False,
    }
    atomic_write_json(output / MANIFEST_NAME, manifest)
    atomic_write_json(
        output / RECEIPT_NAME,
        {
            "schema": "frothseg.affinity-graph-working-seal/v1",
            "manifest_sha256": _sha256(output / MANIFEST_NAME),
            "archive_sha256": manifest["archive"]["sha256"],
        },
    )
    return manifest


def verify_working_cache(output: Path) -> tuple[dict, dict[str, np.ndarray]]:
    output = Path(output)
    manifest_path = output / MANIFEST_NAME
    receipt_path = output / RECEIPT_NAME
    archive_path = output / ARCHIVE_NAME
    if not manifest_path.is_file() or not receipt_path.is_file() or not archive_path.is_file():
        raise RuntimeError("sealed N5 working cache is missing")
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("manifest_sha256") != _sha256(manifest_path):
        raise RuntimeError("N5 working manifest is stale or tampered")
    if receipt.get("archive_sha256") != _sha256(archive_path):
        raise RuntimeError("N5 working archive is stale or tampered")
    if manifest.get("working_contract_sha256") != WORKING_CONTRACT_SHA256:
        raise RuntimeError("N5 working contract mismatch")
    if manifest.get("test_pixels_materialized") is not False:
        raise RuntimeError("N5 working cache contains forbidden test pixels")
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if arrays["images"].shape != (320, 192, 192) or arrays["labels"].shape != (320, 192, 192):
        raise RuntimeError("N5 working cache array contract mismatch")
    counts = {split: int(np.sum(arrays["splits"] == split)) for split in WORKING_SPLITS}
    if counts != EXPECTED_COUNTS:
        raise RuntimeError("N5 working cache split contract mismatch")
    return manifest, arrays


def select_split(cache: Mapping[str, np.ndarray], split: str) -> dict[str, np.ndarray]:
    if split not in WORKING_SPLITS:
        raise ValueError("N5 working cache exposes only train, validation, and calibration")
    selector = cache["splits"] == split
    return {key: values[selector] for key, values in cache.items()}
