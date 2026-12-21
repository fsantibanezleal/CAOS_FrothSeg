"""Materialize the N8 working-only frozen-arm surface outside the repository."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from research.frontier.affinity_graph.training import load_frozen_fields
from research.frontier.affinity_graph.working_data import verify_working_cache
from research.frontier.morph_affinity.evaluator import _frozen_predictions, _surface
from research.frontier.morph_affinity.protocol import canonical_bindings
from research.frontier.morph_affinity.selector import consensus_repair

ARCHIVE_NAME = "working-arms-v1.npz"
MANIFEST_NAME = "working-arms-v1.json"
SEAL_NAME = "working-arms-v1.seal.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_output(output: Path) -> Path:
    training = os.environ.get("CAOS_TRAINING_ROOT")
    if not training:
        raise RuntimeError("CAOS_TRAINING_ROOT is required")
    expected = (Path(training).resolve() / "n8-pareto-router").resolve()
    output = Path(output).resolve()
    if output != expected:
        raise RuntimeError(f"N8 output must resolve exactly to {expected}")
    return output


def _encode_predictions(
    predictions: Sequence[np.ndarray | BaseException],
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    masks = np.zeros((len(predictions), *shape), dtype=np.int32)
    valid = np.zeros(len(predictions), dtype=bool)
    errors = np.full(len(predictions), "", dtype="U512")
    for index, prediction in enumerate(predictions):
        if isinstance(prediction, BaseException):
            errors[index] = f"{type(prediction).__name__}: {prediction}"[:512]
            continue
        array = np.asarray(prediction)
        if array.shape != shape or not np.issubdtype(array.dtype, np.integer) or np.any(array < 0):
            errors[index] = "ValueError: malformed frozen-arm prediction"
            continue
        masks[index] = array.astype(np.int32, copy=False)
        valid[index] = True
    return masks, valid, errors


def build_working_arms(output: Path, *, cellpose_loader=None) -> dict:
    """Run all frozen arms once on the 320 working cases and seal the cache."""

    output = _validate_output(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / SEAL_NAME).is_file():
        return verify_working_arms(output)[0]
    if any((output / name).exists() for name in (ARCHIVE_NAME, MANIFEST_NAME)):
        raise RuntimeError("partial N8 working cache already exists")
    n5_output = output.parent / "n5-affinity-graph"
    cache_manifest, cache = verify_working_cache(n5_output)
    _, base_logits = load_frozen_fields(n5_output)
    surface = _surface(cache)
    surface["splits"] = np.asarray(cache["splits"])
    kwargs = {} if cellpose_loader is None else {"cellpose_loader": cellpose_loader}
    arms = _frozen_predictions(n5_output, surface, base_logits, **kwargs)
    repaired: list[np.ndarray | BaseException] = []
    for n5, cellpose in zip(arms["n5"], arms["cellpose_sam"], strict=True):
        if isinstance(n5, BaseException):
            repaired.append(n5)
        elif isinstance(cellpose, BaseException):
            repaired.append(cellpose)
        else:
            try:
                repaired.append(consensus_repair(n5, cellpose, containment_threshold=0.9)[0])
            except (TypeError, ValueError, RuntimeError, FloatingPointError) as error:
                repaired.append(error)
    encoded = {}
    for name, values in (
        ("n1", arms["n1"]),
        ("cellpose_sam", arms["cellpose_sam"]),
        ("morph_affinity", repaired),
    ):
        masks, valid, errors = _encode_predictions(values, surface["images"].shape[1:])
        encoded[f"{name}_masks"] = masks
        encoded[f"{name}_valid"] = valid
        encoded[f"{name}_errors"] = errors
    temporary = output / f"{ARCHIVE_NAME}.{os.getpid()}.{secrets.token_hex(8)}.tmp.npz"
    try:
        np.savez_compressed(
            temporary,
            **surface,
            **encoded,
        )
        os.replace(temporary, output / ARCHIVE_NAME)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {
        "schema": "frothseg.pareto-router-working-arms/v1",
        "sample_count": 320,
        "arms": ["n1", "cellpose_sam", "morph_affinity"],
        "morph_affinity_containment_threshold": 0.9,
        "working_contract_sha256": cache_manifest["working_contract_sha256"],
        "source_cache_sha256": cache_manifest["archive"]["sha256"],
        "bindings": canonical_bindings(n5_output),
        "archive": {
            "path": ARCHIVE_NAME,
            "bytes": (output / ARCHIVE_NAME).stat().st_size,
            "sha256": _sha256(output / ARCHIVE_NAME),
        },
        "protected_surface_created": False,
        "test_or_reserve_read": False,
    }
    _atomic_json(output / MANIFEST_NAME, manifest)
    _atomic_json(
        output / SEAL_NAME,
        {
            "manifest_sha256": _sha256(output / MANIFEST_NAME),
            "archive_sha256": manifest["archive"]["sha256"],
        },
    )
    return manifest


def verify_working_arms(output: Path) -> tuple[dict, dict[str, np.ndarray]]:
    output = Path(output)
    manifest_path, archive_path, seal_path = (
        output / MANIFEST_NAME,
        output / ARCHIVE_NAME,
        output / SEAL_NAME,
    )
    if not manifest_path.is_file() or not archive_path.is_file() or not seal_path.is_file():
        raise RuntimeError("sealed N8 working-arm cache is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("manifest_sha256") != _sha256(manifest_path):
        raise RuntimeError("N8 working-arm manifest digest mismatch")
    if seal.get("archive_sha256") != _sha256(archive_path):
        raise RuntimeError("N8 working-arm archive digest mismatch")
    n5_output = output.parent / "n5-affinity-graph"
    source_manifest, source_cache = verify_working_cache(n5_output)
    if (
        manifest.get("schema") != "frothseg.pareto-router-working-arms/v1"
        or manifest.get("sample_count") != 320
        or manifest.get("arms") != ["n1", "cellpose_sam", "morph_affinity"]
        or manifest.get("morph_affinity_containment_threshold") != 0.9
        or manifest.get("working_contract_sha256") != source_manifest["working_contract_sha256"]
        or manifest.get("source_cache_sha256") != source_manifest["archive"]["sha256"]
        or manifest.get("bindings") != canonical_bindings(n5_output)
        or (manifest.get("archive") or {}).get("path") != ARCHIVE_NAME
        or (manifest.get("archive") or {}).get("bytes") != archive_path.stat().st_size
        or (manifest.get("archive") or {}).get("sha256") != _sha256(archive_path)
    ):
        raise RuntimeError("N8 working-arm manifest differs from its frozen source closure")
    if manifest.get("protected_surface_created") is not False or manifest.get("test_or_reserve_read") is not False:
        raise RuntimeError("N8 working cache crossed the research boundary")
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    required = {
        "images",
        "labels",
        "sample_ids",
        "splits",
        "conditions",
        "group_ids",
        "appearance_indices",
        *(f"{name}_{suffix}" for name in ("n1", "cellpose_sam", "morph_affinity") for suffix in ("masks", "valid", "errors")),
    }
    if set(arrays) != required or arrays.get("images", np.empty(0)).shape != (320, 192, 192):
        raise RuntimeError("N8 working-arm case contract mismatch")
    for name in ("images", "labels", "sample_ids", "splits", "conditions", "group_ids", "appearance_indices"):
        if not np.array_equal(arrays[name], source_cache[name]):
            raise RuntimeError("N8 working-arm source arrays differ from the sealed working cache")
    for name in ("n1", "cellpose_sam", "morph_affinity"):
        masks = arrays[f"{name}_masks"]
        valid = arrays[f"{name}_valid"]
        errors = arrays[f"{name}_errors"]
        if masks.shape != (320, 192, 192) or valid.shape != (320,) or errors.shape != (320,):
            raise RuntimeError(f"N8 {name} prediction arrays violate the case contract")
        if not np.issubdtype(masks.dtype, np.integer) or np.any(masks < 0):
            raise RuntimeError(f"N8 {name} masks are malformed")
        if any(bool(valid[index]) == bool(str(errors[index])) for index in range(320)):
            raise RuntimeError(f"N8 {name} validity and error evidence disagree")
    return manifest, arrays


def decode_arms(arrays: Mapping[str, np.ndarray]) -> dict[str, list[np.ndarray | BaseException]]:
    arms = {}
    for name in ("n1", "cellpose_sam", "morph_affinity"):
        masks = arrays[f"{name}_masks"]
        valid = arrays[f"{name}_valid"]
        errors = arrays[f"{name}_errors"]
        arms[name] = [
            masks[index] if bool(valid[index]) else RuntimeError(str(errors[index]))
            for index in range(len(masks))
        ]
    return arms
