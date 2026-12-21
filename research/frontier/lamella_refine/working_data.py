"""Build a sealed working-only archive without opening consumed-test pixels."""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from fslab.datasets import learned_dataset_matrix  # noqa: E402
from fslab.learning.data_cache import materialize  # noqa: E402

from .protocol import (  # noqa: E402
    StoragePolicy,
    atomic_write_json,
    canonical_comparator_bindings,
    verify_sealed_surface,
)

ARCHIVE_NAME = "working-learned-v2-192.npz"
MANIFEST_NAME = "working-learned-v2-192.json"
RECEIPT_NAME = "working-learned-v2-192.seal.json"
SOURCE_CONTRACT_SHA256 = "5c41f1da13d98f1b02566e5aa607b2aadf573a62221d6b891fd1ead1ca8d9835"
WORKING_CONTRACT_SHA256 = "5866f0b850d8b76c515bb4ea2919c8041d62bf62353d6580699902765fcff404"
WORKING_SPLITS = ("train", "validation", "calibration")
EXPECTED_COUNTS = {"train": 192, "validation": 64, "calibration": 64}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _contract_rows(matrix: Sequence) -> list[dict]:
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


def _digest_rows(matrix: Sequence) -> str:
    payload = json.dumps(_contract_rows(matrix), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _matrix_contract() -> tuple[list, list]:
    source = learned_dataset_matrix(image_size=192, appearance_variants=2)
    if len(source) != 384 or _digest_rows(source) != SOURCE_CONTRACT_SHA256:
        raise RuntimeError("learned-v2 source contract changed")
    working = [sample for sample in source if sample.split in WORKING_SPLITS]
    counts = {split: sum(sample.split == split for sample in working) for split in WORKING_SPLITS}
    if len(working) != 320 or _digest_rows(working) != WORKING_CONTRACT_SHA256 or counts != EXPECTED_COUNTS:
        raise RuntimeError("learned-v2 working-only contract changed")
    return source, working


def _producer_hashes() -> dict[str, str]:
    paths = {
        "datasets.py": PIPELINE / "fslab/datasets.py",
        "data_cache.py": PIPELINE / "fslab/learning/data_cache.py",
        "froth_gen.py": PIPELINE / "fslab/science/froth_gen.py",
        "working_data.py": Path(__file__).resolve(),
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(stream.getvalue())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            descriptor = os.open(path.parent, os.O_RDONLY)
            os.fsync(descriptor)
            os.close(descriptor)
        except OSError:
            pass
    finally:
        temporary.unlink(missing_ok=True)


def build_working_cache(output: Path) -> dict:
    policy = StoragePolicy.production()
    output = policy.validate_output(output)
    verified = verify_sealed_surface(output)
    if canonical_comparator_bindings() != verified["seal"]["comparators"]:
        raise RuntimeError("comparator binding drifted before working-cache construction")
    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / ARCHIVE_NAME
    manifest_path = output / MANIFEST_NAME
    receipt_path = output / RECEIPT_NAME
    if receipt_path.is_file():
        return verify_working_cache(output)[0]
    if archive_path.exists() or manifest_path.exists():
        raise RuntimeError("partial unsealed working-only archive already exists")
    _, working = _matrix_contract()
    images, labels = materialize(working, 192)
    _atomic_npz(
        archive_path,
        images=images,
        labels=labels,
        sample_ids=np.asarray([sample.record.sample_id for sample in working]),
        splits=np.asarray([sample.split for sample in working]),
        conditions=np.asarray([sample.condition_id for sample in working]),
        group_ids=np.asarray([sample.record.group_id for sample in working]),
        appearance_indices=np.asarray([sample.appearance_index for sample in working], dtype=np.int16),
    )
    manifest = {
        "schema": "frothseg.lamella-refine-working-cache/v1",
        "source_contract_sha256": SOURCE_CONTRACT_SHA256,
        "working_contract_sha256": WORKING_CONTRACT_SHA256,
        "split_counts": EXPECTED_COUNTS,
        "sample_count": 320,
        "image_size": 192,
        "producer_sha256": _producer_hashes(),
        "archive": {
            "path": ARCHIVE_NAME,
            "bytes": archive_path.stat().st_size,
            "sha256": _sha256(archive_path),
        },
        "test_pixels_materialized": False,
    }
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(
        receipt_path,
        {
            "schema": "frothseg.lamella-refine-working-cache-seal/v1",
            "manifest_sha256": _sha256(manifest_path),
            "archive_sha256": manifest["archive"]["sha256"],
            "producer_sha256": manifest["producer_sha256"],
        },
    )
    return manifest


def verify_working_cache(output: Path) -> tuple[dict, dict[str, np.ndarray]]:
    output = Path(output)
    manifest_path, receipt_path = output / MANIFEST_NAME, output / RECEIPT_NAME
    if not manifest_path.is_file() or not receipt_path.is_file():
        raise RuntimeError("sealed working-only archive is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    archive_path = output / manifest.get("archive", {}).get("path", "")
    if (
        receipt.get("manifest_sha256") != _sha256(manifest_path)
        or receipt.get("archive_sha256") != _sha256(archive_path)
        or receipt.get("producer_sha256") != _producer_hashes()
        or manifest.get("source_contract_sha256") != SOURCE_CONTRACT_SHA256
        or manifest.get("working_contract_sha256") != WORKING_CONTRACT_SHA256
        or manifest.get("split_counts") != EXPECTED_COUNTS
        or manifest.get("producer_sha256") != _producer_hashes()
        or manifest.get("test_pixels_materialized") is not False
    ):
        raise RuntimeError("working-only archive evidence is stale or tampered")
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    counts = {split: int(np.sum(arrays["splits"] == split)) for split in WORKING_SPLITS}
    if (
        arrays["images"].shape != (320, 192, 192)
        or arrays["images"].dtype != np.uint8
        or arrays["labels"].shape != (320, 192, 192)
        or arrays["labels"].dtype != np.uint16
        or set(np.unique(arrays["splits"])) != set(WORKING_SPLITS)
        or counts != EXPECTED_COUNTS
    ):
        raise RuntimeError("working-only archive array contract mismatch")
    _, working = _matrix_contract()
    expected = {
        "sample_ids": np.asarray([sample.record.sample_id for sample in working]),
        "splits": np.asarray([sample.split for sample in working]),
        "conditions": np.asarray([sample.condition_id for sample in working]),
        "group_ids": np.asarray([sample.record.group_id for sample in working]),
        "appearance_indices": np.asarray([sample.appearance_index for sample in working], dtype=np.int16),
    }
    if any(not np.array_equal(arrays[name], values) for name, values in expected.items()):
        raise RuntimeError("working-only archive case identities differ from the frozen contract")
    return manifest, arrays


def select_split(cache: Mapping[str, np.ndarray], split: str) -> dict[str, np.ndarray]:
    if split not in WORKING_SPLITS:
        raise ValueError("N3 working cache exposes only train, validation, and calibration")
    selector = cache["splits"] == split
    return {key: value[selector] for key, value in cache.items()}
