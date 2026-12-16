"""Verified compact model artifacts resolved into an external runtime cache."""
from __future__ import annotations

import hashlib
import lzma
import os
import shutil
from pathlib import Path

CHUNK_BYTES = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_xz(checkpoint: Path, archive: Path | None = None) -> dict:
    """Write a lossless XZ envelope and return its complete manifest fields."""
    checkpoint = checkpoint.resolve()
    archive = (archive or checkpoint.with_suffix(checkpoint.suffix + ".xz")).resolve()
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(f".{archive.name}.partial-{os.getpid()}")
    try:
        with checkpoint.open("rb") as source, lzma.open(
            partial, "wb", preset=9 | lzma.PRESET_EXTREME
        ) as destination:
            shutil.copyfileobj(source, destination, CHUNK_BYTES)
        os.replace(partial, archive)
    finally:
        partial.unlink(missing_ok=True)
    return {
        "path": archive.name,
        "bytes": archive.stat().st_size,
        "sha256": sha256_file(archive),
        "compression": "xz",
        "decoded": {
            "filename": checkpoint.name,
            "bytes": checkpoint.stat().st_size,
            "sha256": sha256_file(checkpoint),
        },
    }


def _external_cache_root(explicit: Path | None) -> Path:
    raw = explicit
    if raw is None and os.environ.get("CAOS_MODELS_ROOT"):
        raw = Path(os.environ["CAOS_MODELS_ROOT"])
    if raw is None and os.environ.get("CAOS_TEMP_ROOT"):
        raw = Path(os.environ["CAOS_TEMP_ROOT"])
    if raw is None:
        raise RuntimeError(
            "Compressed model inference requires CAOS_MODELS_ROOT or CAOS_TEMP_ROOT "
            "to name an external runtime cache."
        )
    if not raw.is_absolute():
        raise ValueError("Model runtime cache must be an absolute path")
    return raw.expanduser().resolve()


def resolve_inference_weights(
    model_dir: Path, manifest: dict, *, cache_root: Path | None = None
) -> tuple[Path, str]:
    """Return a verified runtime checkpoint and its decoded SHA-256."""
    model_dir = model_dir.resolve()
    spec = manifest["inference_weights"]
    artifact = (model_dir / spec["path"]).resolve()
    if not artifact.is_relative_to(model_dir):
        raise ValueError("Model artifact path must stay inside its model directory")
    if artifact.stat().st_size != int(spec["bytes"]):
        raise ValueError(f"{artifact}: artifact byte count mismatch")
    artifact_digest = sha256_file(artifact)
    if artifact_digest != spec["sha256"]:
        raise ValueError(f"{artifact}: artifact checksum mismatch")
    compression = spec.get("compression")
    if compression is None:
        return artifact, artifact_digest
    if compression != "xz":
        raise ValueError(f"{artifact}: unsupported model compression {compression!r}")

    decoded = spec.get("decoded")
    if not isinstance(decoded, dict):
        raise ValueError(f"{artifact}: compressed model is missing decoded metadata")
    decoded_digest = str(decoded["sha256"])
    target = (
        _external_cache_root(cache_root)
        / "frothseg-model-artifacts"
        / decoded_digest
        / str(decoded["filename"])
    ).resolve()
    if target.is_relative_to(model_dir):
        raise ValueError("Decoded checkpoint cache must stay outside the model directory")
    expected_bytes = int(decoded["bytes"])
    if target.is_file() and target.stat().st_size == expected_bytes:
        if sha256_file(target) == decoded_digest:
            return target, decoded_digest

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial-{os.getpid()}")
    try:
        digest = hashlib.sha256()
        decoded_bytes = 0
        with lzma.open(artifact, "rb") as source, partial.open("wb") as destination:
            for chunk in iter(lambda: source.read(CHUNK_BYTES), b""):
                destination.write(chunk)
                digest.update(chunk)
                decoded_bytes += len(chunk)
        if decoded_bytes != expected_bytes or digest.hexdigest() != decoded_digest:
            raise ValueError(f"{artifact}: decoded checkpoint verification failed")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target, decoded_digest
