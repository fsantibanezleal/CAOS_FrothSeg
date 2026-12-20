"""Fail-closed generation-3 sealing and single-use confirmation access.

This module deliberately separates byte generation and cryptographic registration from
archive reading.  The builder never calls ``numpy.load``; the only study reader requires an
already-spent ledger whose seal and artifact digests still match.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from fslab.datasets import (  # noqa: E402
    _condition_specs,
    _group_samples,
    learned_dataset_matrix,
    reserve_dataset_matrix,
    reserve_g2_matrix,
)
from fslab.science.froth_gen import FrothSpec, generate  # noqa: E402

CONFIRMATION_CONDITIONS = 16
GROUPS_PER_CONDITION = 8
APPEARANCES_PER_GROUP = 2
CONFIRMATION_GROUPS = CONFIRMATION_CONDITIONS * GROUPS_PER_CONDITION
CONFIRMATION_SAMPLES = CONFIRMATION_GROUPS * APPEARANCES_PER_GROUP
IMAGE_SIZE = 192
GEOMETRY_SEED_BASE = 5_000_000
SOURCE_ID = "frothseg-synthetic-v3-confirmation"
ARCHIVE_NAME = "confirmation-g3.npz.age"
MANIFEST_NAME = "confirmation-g3.manifest.json"
SEAL_NAME = "confirmation-g3.seal.json"
ORACLE_REPORT_NAME = "oracle-diagnostic.json"
ORACLE_SEAL_NAME = "oracle-diagnostic.seal.json"
DEVELOPMENT_REPORT_NAME = "development-admission.json"
DEVELOPMENT_SEAL_NAME = "development-admission.seal.json"
KEYS = ("sample_id", "group_id", "geometry_seed", "appearance_seed")
N1_RUN_SHA256 = "ea07d97c14a3517b31479b59d2265d1478efbe3ed9b94a6813614705b5f9f658"
CELLPOSE_RUN_SHA256 = "a5212d24fd4957da49c38d04e16dc361c685cbf0440bf27b615211b5907d30bc"
N1_CONFIG_SHA256 = "a142b35964cca06c1c0da32ffecab0ffc15fd97646f59305838185a99cdd3318"
N1_CALIBRATION_SHA256 = "03a72adafb58827bac42346c33ffca687050a19a9fd6808ce0697c9b59f0ca29"
CELLPOSE_PARAMETERS_SHA256 = "75e0bab39562400687525e32740b89f0a785f51a75b4a5a98300ac4f5bb85004"
CELLPOSE_DECODER_SHA256 = "d0ac8e17676d34029c799831b155e6494ce500db670587cdd1292ed9bd36a2bd"


@dataclass(frozen=True)
class ArtifactSource:
    """Paths from which a binding is derived; callers never supply digest values."""

    run_path: Path
    weight_paths: tuple[Path, ...]
    decoder_path: Path
    settings_path: Path


@dataclass(frozen=True)
class StoragePolicy:
    training_root: Path
    temp_root: Path
    test_only: bool = False

    @classmethod
    def production(cls) -> "StoragePolicy":
        training = os.environ.get("CAOS_TRAINING_ROOT")
        temporary = os.environ.get("CAOS_TEMP_ROOT")
        if not training or not temporary:
            raise RuntimeError("CAOS_TRAINING_ROOT and CAOS_TEMP_ROOT are required")
        return cls(Path(training), Path(temporary))

    @classmethod
    def testing(cls, root: Path) -> "StoragePolicy":
        if "PYTEST_CURRENT_TEST" not in os.environ:
            raise RuntimeError("test storage injection is pytest-only")
        return cls(Path(root), Path(root) / "temp", test_only=True)

    def validate_output(self, output: Path) -> Path:
        output = Path(output).resolve()
        if self.test_only:
            expected = Path(self.training_root).resolve()
        else:
            training = Path(self.training_root).resolve()
            temporary = Path(self.temp_root).resolve()
            if (
                training.drive.casefold() != "e:"
                or temporary.drive.casefold() != "e:"
                or training.name != "FrothSeg"
                or temporary.name != "FrothSeg"
                or training.parent.name != "_Training"
                or temporary.parent.name != "_Temp"
            ):
                raise RuntimeError("BS-3 roots must resolve under the designated E-drive roots")
            expected = (training / "n3-lamella-refine").resolve()
        if output != expected:
            raise RuntimeError(f"BS-3 output must resolve exactly to {expected}")
        return output


@dataclass(frozen=True)
class BurnResult:
    state: str
    capability: str


class AgeCrypto:
    """age CLI adapter; plaintext exists only in memory."""

    def __init__(self, executable: str = "age.exe") -> None:
        self.executable = executable

    def encrypt(self, plaintext: bytes, *, recipient: str, output: Path) -> None:
        completed = subprocess.run(
            [self.executable, "-r", recipient, "-o", str(output)],
            input=plaintext,
            capture_output=True,
        )
        if completed.returncode:
            raise RuntimeError(f"age encryption failed: {completed.stderr.decode(errors='replace')}")

    def decrypt(self, ciphertext: bytes, *, identity: Path) -> bytes:
        completed = subprocess.run(
            [self.executable, "-d", "-i", str(identity)],
            input=ciphertext,
            capture_output=True,
        )
        if completed.returncode:
            raise RuntimeError(f"age decryption failed: {completed.stderr.decode(errors='replace')}")
        return completed.stdout

    def recipient_for_identity(self, identity: Path) -> str:
        completed = subprocess.run(
            ["age-keygen.exe", "-y", str(identity)],
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            raise RuntimeError(f"age identity validation failed: {completed.stderr}")
        return completed.stdout.strip()


class TestCrypto:
    """Explicit pytest-only reversible fixture, never accepted by production policy."""

    recipient = "age1pytestfixture"
    identity = Path("pytest-fixture-identity")

    def _check(self) -> None:
        if "PYTEST_CURRENT_TEST" not in os.environ:
            raise RuntimeError("fixture crypto is pytest-only")

    def encrypt(self, plaintext: bytes, *, recipient: str, output: Path) -> None:
        self._check()
        if recipient != self.recipient:
            raise RuntimeError("fixture recipient mismatch")
        output.write_bytes(b"TESTAGE1" + bytes(value ^ 0xA5 for value in plaintext))

    def decrypt(self, ciphertext: bytes, *, identity: Path) -> bytes:
        self._check()
        if Path(identity) != self.identity or not ciphertext.startswith(b"TESTAGE1"):
            raise RuntimeError("fixture identity mismatch")
        return bytes(value ^ 0xA5 for value in ciphertext[8:])

    def recipient_for_identity(self, identity: Path) -> str:
        self._check()
        if Path(identity) != self.identity:
            raise RuntimeError("fixture identity mismatch")
        return self.recipient


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _fsync_parent(path: Path) -> None:
    try:
        descriptor = os.open(str(path.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def atomic_write_json(
    path: Path,
    document: Mapping,
    *,
    crash_at: str | None = None,
    forbid_spent_reopen: bool = False,
) -> None:
    """Fsync a complete sibling before replace; crash hooks exercise both boundaries."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if forbid_spent_reopen and path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current.get("state") == "spent" and document.get("state") != "spent":
            raise RuntimeError("invalid spent-to-unspent ledger transition")
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    try:
        with temporary.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if crash_at == "before_replace":
            raise RuntimeError("injected-before-replace")
        os.replace(temporary, path)
        _fsync_parent(path)
        if crash_at == "after_replace":
            raise RuntimeError("injected-after-replace")
    finally:
        if temporary.exists():
            temporary.unlink()


def _row_from_sample(sample) -> dict:
    return {
        "sample_id": sample.record.sample_id,
        "group_id": sample.record.group_id,
        "condition_id": sample.condition_id,
        "appearance_index": int(sample.appearance_index),
        "geometry_seed": int(sample.spec.seed),
        "appearance_seed": int(sample.spec.appearance_seed),
        "split": str(sample.split),
        "source_id": sample.record.source_id,
        "spec": asdict(sample.spec),
    }


def confirmation_plan() -> list[dict]:
    rows: list[dict] = []
    for condition_index, condition in enumerate(_condition_specs()):
        for group_index in range(GROUPS_PER_CONDITION):
            geometry_seed = GEOMETRY_SEED_BASE + condition_index * 10_000 + group_index * 100
            samples = _group_samples(
                condition=condition,
                group_id=f"syn3-{condition.name}-g{group_index:02d}",
                geometry_seed=geometry_seed,
                split="confirmation",
                latent_index=group_index,
                image_size=IMAGE_SIZE,
                appearance_variants=APPEARANCES_PER_GROUP,
                source_id=SOURCE_ID,
            )
            rows.extend(_row_from_sample(sample) for sample in samples)
    return rows


def _key_sets(rows: Iterable[dict]) -> dict[str, set]:
    materialized = list(rows)
    return {key: {row[key] for row in materialized} for key in KEYS}


def _sample_key_sets(samples: Iterable) -> dict[str, set]:
    rows = (_row_from_sample(sample) for sample in samples)
    return _key_sets(rows)


def protected_key_sets() -> dict[str, dict[str, set]]:
    """Generate protected metadata only; no archive or rendered pixel is opened."""

    return {
        "working": _sample_key_sets(learned_dataset_matrix()),
        "reserve_g1": _sample_key_sets(reserve_dataset_matrix()),
        "reserve_g2": _sample_key_sets(reserve_g2_matrix()),
    }


def _validate_plan(rows: Sequence[dict]) -> None:
    if len(rows) != CONFIRMATION_SAMPLES:
        raise ValueError(f"confirmation requires {CONFIRMATION_SAMPLES} samples")
    sample_ids = {row["sample_id"] for row in rows}
    groups = {row["group_id"] for row in rows}
    conditions = {row["condition_id"] for row in rows}
    if len(sample_ids) != CONFIRMATION_SAMPLES:
        raise ValueError("confirmation sample ids are not unique")
    if len(groups) != CONFIRMATION_GROUPS:
        raise ValueError(f"confirmation requires {CONFIRMATION_GROUPS} groups")
    if len(conditions) != CONFIRMATION_CONDITIONS:
        raise ValueError(f"confirmation requires {CONFIRMATION_CONDITIONS} conditions")
    for condition in conditions:
        condition_rows = [row for row in rows if row["condition_id"] == condition]
        condition_groups = {row["group_id"] for row in condition_rows}
        if len(condition_groups) != GROUPS_PER_CONDITION or len(condition_rows) != 16:
            raise ValueError(f"{condition}: confirmation group/appearance count mismatch")
    if any(row.get("split") != "confirmation" or row.get("source_id") != SOURCE_ID for row in rows):
        raise ValueError("confirmation split/source identity mismatch")
    canonical = confirmation_plan()
    if _canonical_digest(rows) != _canonical_digest(canonical):
        raise ValueError(
            "confirmation row contract differs from the canonical condition/id/seed/spec formula"
        )


def _overlap_proof(rows: Sequence[dict]) -> dict:
    candidate = _key_sets(rows)
    protected = protected_key_sets()
    overlaps: dict[str, dict[str, list]] = {}
    for generation, keys in protected.items():
        overlaps[generation] = {}
        for key in KEYS:
            values = sorted(candidate[key] & keys[key])
            overlaps[generation][key] = values[:10]
            if values:
                raise ValueError(f"confirmation overlaps {generation} on {key}: {values[:3]}")
    return {
        "passed": True,
        "keys": list(KEYS),
        "candidate_digests": {key: _canonical_digest(sorted(candidate[key])) for key in KEYS},
        "protected_digests": {
            generation: {key: _canonical_digest(sorted(values[key])) for key in KEYS}
            for generation, values in protected.items()
        },
        "overlaps": overlaps,
    }


def _derive_binding(source: ArtifactSource, *, expected_method: str) -> dict:
    paths = (source.run_path, *source.weight_paths, source.decoder_path, source.settings_path)
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("missing artifact binding source: " + ", ".join(missing))
    try:
        run = json.loads(source.run_path.read_text(encoding="utf-8"))
        json.loads(source.decoder_path.read_text(encoding="utf-8"))
        json.loads(source.settings_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError(f"artifact binding JSON is malformed: {error}") from error
    if run.get("method") != expected_method:
        raise RuntimeError(
            f"artifact binding method mismatch: expected {expected_method}, got {run.get('method')!r}"
        )
    weight_rows = [
        {"path": str(path.resolve()), "sha256": _sha256(path), "bytes": path.stat().st_size}
        for path in source.weight_paths
    ]
    return {
        "method": expected_method,
        "run": {"path": str(source.run_path.resolve()), "sha256": _sha256(source.run_path)},
        "weights": weight_rows,
        "weights_digest": _canonical_digest(weight_rows),
        "decoder": {"path": str(source.decoder_path.resolve()), "sha256": _sha256(source.decoder_path)},
        "settings": {"path": str(source.settings_path.resolve()), "sha256": _sha256(source.settings_path)},
    }


def _fixture_comparator_bindings(sources: Mapping[str, ArtifactSource]) -> dict:
    if "PYTEST_CURRENT_TEST" not in os.environ:
        raise RuntimeError("fixture comparator resolver is pytest-only")
    if set(sources) != {"n1", "cellpose_sam"}:
        raise ValueError("comparator sources must contain exactly n1 and cellpose_sam")
    return {
        "n1": _derive_binding(sources["n1"], expected_method="lamellastar"),
        "cellpose_sam": _derive_binding(sources["cellpose_sam"], expected_method="cellpose_sam"),
    }


@dataclass(frozen=True)
class FixtureBindingResolver:
    sources: Mapping[str, ArtifactSource]

    def __call__(self) -> dict:
        return _fixture_comparator_bindings(self.sources)


@dataclass(frozen=True)
class FixtureCandidateResolver:
    source: ArtifactSource

    def __call__(self, _output: Path) -> dict:
        if "PYTEST_CURRENT_TEST" not in os.environ:
            raise RuntimeError("fixture candidate resolver is pytest-only")
        return _derive_binding(self.source, expected_method="lamella_refine")


def canonical_comparator_bindings() -> dict:
    """Resolve only the two repository-authoritative comparator releases."""

    n1_dir = ROOT / "models" / "lamellastar-v1"
    n1_run_path = n1_dir / "run.json"
    if _sha256(n1_run_path) != N1_RUN_SHA256:
        raise RuntimeError("canonical N1 release-manifest hash mismatch")
    n1 = json.loads(n1_run_path.read_text(encoding="utf-8"))
    if n1.get("method") != "lamellastar" or n1.get("kind") != "ensemble":
        raise RuntimeError("canonical N1 run identity mismatch")
    members = n1.get("members") or []
    if [member.get("seed") for member in members] != [20260725, 20260726, 20260727] or len(members) != 3:
        raise RuntimeError("canonical N1 requires exactly the three published seeds")
    weight_rows = []
    seen: set[Path] = set()
    for member in members:
        declared = member.get("weights") or {}
        path = (n1_dir / declared.get("path", "")).resolve()
        if path in seen or not path.is_file() or n1_dir.resolve() not in path.parents:
            raise RuntimeError("canonical N1 member path is missing, duplicated, or redirected")
        seen.add(path)
        actual = _sha256(path)
        if actual != declared.get("sha256") or path.stat().st_size != declared.get("bytes"):
            raise RuntimeError("canonical N1 member hash/size differs from run.json")
        weight_rows.append({"path": str(path), "sha256": actual, "bytes": path.stat().st_size})
    config = n1.get("config") or {}
    if (
        _canonical_digest(config) != N1_CONFIG_SHA256
        or _canonical_digest(n1.get("calibration")) != N1_CALIBRATION_SHA256
    ):
        raise RuntimeError("canonical N1 embedded config/calibration digest mismatch")
    if config.get("ensemble_mode") != "logit-mean" or config.get("seeds") != [20260725, 20260726, 20260727]:
        raise RuntimeError("canonical N1 ensemble settings mismatch")
    n1_binding = {
        "method": "lamellastar",
        "run": {"path": str(n1_run_path.resolve()), "sha256": _sha256(n1_run_path)},
        "weights": weight_rows,
        "weights_digest": _canonical_digest(weight_rows),
        "decoder_sha256": _canonical_digest(n1.get("calibration")),
        "settings_sha256": _canonical_digest(config),
    }

    cp_dir = ROOT / "models" / "cellpose-sam-cpsam-v2"
    cp_run_path = cp_dir / "run.json"
    if _sha256(cp_run_path) != CELLPOSE_RUN_SHA256:
        raise RuntimeError("canonical Cellpose-SAM release-manifest hash mismatch")
    cp = json.loads(cp_run_path.read_text(encoding="utf-8"))
    if cp.get("method") != "cellpose_sam" or cp.get("engine") != "cellpose":
        raise RuntimeError("canonical Cellpose-SAM run identity mismatch")
    pretrained = cp.get("pretrained_model") or {}
    checkpoint = (cp.get("fine_tuning") or {}).get("checkpoint") or {}
    if pretrained.get("sha256") != checkpoint.get("sha256") or pretrained.get(
        "path_local_cache"
    ) != checkpoint.get("path"):
        raise RuntimeError("Cellpose-SAM checkpoint declarations disagree")
    cp_path = (ROOT / str(pretrained.get("path_local_cache", "")).replace("\\", "/")).resolve()
    if not cp_path.is_file() or ROOT.resolve() not in cp_path.parents:
        raise RuntimeError("canonical Cellpose-SAM checkpoint is missing or redirected")
    cp_hash = _sha256(cp_path)
    if cp_hash != pretrained.get("sha256") or cp_path.stat().st_size != pretrained.get("bytes"):
        raise RuntimeError("canonical Cellpose-SAM checkpoint hash/size differs from run.json")
    parameters = cp.get("parameters") or {}
    decoder = {"engine": cp.get("engine"), "engine_version": cp.get("engine_version")}
    if (
        _canonical_digest(parameters) != CELLPOSE_PARAMETERS_SHA256
        or _canonical_digest(decoder) != CELLPOSE_DECODER_SHA256
    ):
        raise RuntimeError("canonical Cellpose-SAM parameter/decoder digest mismatch")
    if set(parameters) != {
        "batch_size",
        "normalize",
        "diameter",
        "flow_threshold",
        "cellprob_threshold",
        "min_size",
    }:
        raise RuntimeError("canonical Cellpose-SAM inference settings changed")
    cp_binding = {
        "method": "cellpose_sam",
        "run": {"path": str(cp_run_path.resolve()), "sha256": _sha256(cp_run_path)},
        "weights": [{"path": str(cp_path), "sha256": cp_hash, "bytes": cp_path.stat().st_size}],
        "weights_digest": _canonical_digest(
            [{"path": str(cp_path), "sha256": cp_hash, "bytes": cp_path.stat().st_size}]
        ),
        "decoder_sha256": _canonical_digest(decoder),
        "settings_sha256": _canonical_digest(parameters),
    }
    return {"n1": n1_binding, "cellpose_sam": cp_binding}


def canonical_candidate_binding(output: Path) -> dict:
    from .model import CALIBRATION_GRID, SEEDS, CandidateConfig

    identity_path = Path(output) / "candidate-identity.json"
    if not identity_path.is_file():
        raise FileNotFoundError("canonical LamellaRefine candidate identity is missing")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    expected_configs = [CandidateConfig(seed).to_contract() for seed in SEEDS]
    if (
        identity.get("schema") != "frothseg.lamella-refine-candidate/v1"
        or identity.get("method") != "lamella_refine"
        or identity.get("seeds") != list(SEEDS)
        or identity.get("configs") != expected_configs
        or identity.get("checkpoint_selection") != "minimum composite validation loss; first epoch wins ties"
    ):
        raise RuntimeError("candidate identity trajectory/configuration mismatch")
    resume_digest = identity.get("resume_history_sha256")
    if not isinstance(resume_digest, str) or len(resume_digest) != 64:
        raise RuntimeError("candidate identity requires a resume-history digest")
    calibration = identity.get("calibration")
    if not isinstance(calibration, dict) or set(calibration) != set(CALIBRATION_GRID):
        raise RuntimeError("candidate identity calibration schema mismatch")
    if any(calibration[name] not in CALIBRATION_GRID[name] for name in CALIBRATION_GRID):
        raise RuntimeError("candidate identity calibration escapes the preregistered grid")
    paths = [Path(value).resolve() for value in identity.get("artifacts", [])]
    if not paths or len(paths) != len(set(paths)):
        raise RuntimeError("candidate identity requires unique run and weight artifacts")
    root = Path(output).resolve()
    rows = []
    for path in paths:
        if not path.is_file() or root not in path.parents:
            raise RuntimeError("candidate artifact is missing or escapes the BS-3 output root")
        rows.append({"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size})
    if rows != identity.get("bindings"):
        raise RuntimeError("candidate artifact binding differs from candidate-identity.json")
    selected = identity.get("selected_checkpoints")
    if not isinstance(selected, list) or len(selected) != 3:
        raise RuntimeError("candidate identity requires exactly three selected checkpoints")
    if [item.get("seed") for item in selected] != list(SEEDS):
        raise RuntimeError("candidate selected-checkpoint seeds mismatch")
    by_path = {row["path"]: row for row in rows}
    for item in selected:
        path = str(Path(item.get("path", "")).resolve())
        if path not in by_path or item.get("sha256") != by_path[path]["sha256"]:
            raise RuntimeError("candidate selected checkpoint is not bound to the artifact set")
    return {"method": "lamella_refine", "identity_sha256": _sha256(identity_path), "artifacts": rows}


def _default_materializer(rows: Sequence[dict], image_size: int) -> tuple[np.ndarray, np.ndarray]:
    images = np.empty((len(rows), image_size, image_size), dtype=np.uint8)
    labels = np.empty((len(rows), image_size, image_size), dtype=np.uint16)
    for index, row in enumerate(rows):
        scene = generate(FrothSpec(**row["spec"]))
        images[index] = np.round(scene["image"] * 255).astype(np.uint8)
        labels[index] = scene["labels"].astype(np.uint16)
    return images, labels


def _archive_bytes(rows: Sequence[dict], images: np.ndarray, labels: np.ndarray) -> bytes:
    expected = (CONFIRMATION_SAMPLES, IMAGE_SIZE, IMAGE_SIZE)
    if images.shape != expected or labels.shape != expected:
        raise ValueError(f"materializer shape mismatch: {images.shape}, {labels.shape}, expected {expected}")
    if images.dtype != np.uint8 or labels.dtype != np.uint16:
        raise ValueError("confirmation materializer must return uint8 images and uint16 labels")
    stream = io.BytesIO()
    np.savez_compressed(
        stream,
        images=images,
        labels=labels,
        sample_ids=np.asarray([row["sample_id"] for row in rows]),
        group_ids=np.asarray([row["group_id"] for row in rows]),
        conditions=np.asarray([row["condition_id"] for row in rows]),
        appearance_indices=np.asarray([row["appearance_index"] for row in rows], dtype=np.int16),
        geometry_seeds=np.asarray([row["geometry_seed"] for row in rows], dtype=np.int64),
        appearance_seeds=np.asarray([row["appearance_seed"] for row in rows], dtype=np.int64),
    )
    return stream.getvalue()


def _create_and_seal_confirmation_impl(
    output: Path,
    *,
    rows: Sequence[dict] | None = None,
    materializer: Callable = _default_materializer,
    binding_resolver: Callable[[], dict] = canonical_comparator_bindings,
    crypto=None,
    recipient: str | None = None,
    storage_policy: StoragePolicy | None = None,
    crash_at: str | None = None,
) -> dict:
    """Generate, hash, register and seal without ever loading the written archive."""

    policy = storage_policy or StoragePolicy.production()
    output = policy.validate_output(Path(output))
    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / ARCHIVE_NAME
    manifest_path = output / MANIFEST_NAME
    seal_path = output / SEAL_NAME
    if seal_path.exists():
        return verify_sealed_surface(output)["manifest"]
    if archive_path.exists() or manifest_path.exists():
        raise RuntimeError("incomplete or unregistered confirmation surface already exists")

    if binding_resolver is not canonical_comparator_bindings and not (
        policy.test_only and isinstance(binding_resolver, FixtureBindingResolver)
    ):
        raise RuntimeError("only the canonical comparator resolver is allowed outside pytest fixtures")
    crypto = crypto or AgeCrypto()
    if isinstance(crypto, TestCrypto) and not policy.test_only:
        raise RuntimeError("fixture crypto is forbidden for production sealing")
    recipient = recipient or os.environ.get("CAOS_CONFIRMATION_AGE_RECIPIENT")
    if not recipient:
        raise RuntimeError("CAOS_CONFIRMATION_AGE_RECIPIENT is required before sealing")

    plan = [dict(row) for row in (rows if rows is not None else confirmation_plan())]
    overlap = _overlap_proof(plan)
    _validate_plan(plan)
    comparator_bindings = binding_resolver()
    images, labels = materializer(plan, IMAGE_SIZE)
    plaintext = _archive_bytes(plan, images, labels)
    del images, labels
    encrypted_tmp = archive_path.with_name(f"{archive_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        crypto.encrypt(plaintext, recipient=recipient, output=encrypted_tmp)
        plaintext = b""
        with encrypted_tmp.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(encrypted_tmp, archive_path)
        _fsync_parent(archive_path)
    finally:
        plaintext = b""
        encrypted_tmp.unlink(missing_ok=True)

    generator_path = Path(sys.modules[generate.__module__].__file__).resolve()
    manifest = {
        "schema": "frothseg.lamella-refine-confirmation-manifest/v1",
        "source_id": SOURCE_ID,
        "split": "confirmation",
        "sample_count": CONFIRMATION_SAMPLES,
        "group_count": CONFIRMATION_GROUPS,
        "condition_count": CONFIRMATION_CONDITIONS,
        "groups_per_condition": GROUPS_PER_CONDITION,
        "appearances_per_group": APPEARANCES_PER_GROUP,
        "image_size": IMAGE_SIZE,
        "geometry_seed_base": GEOMETRY_SEED_BASE,
        "archive": {
            "path": ARCHIVE_NAME,
            "bytes": archive_path.stat().st_size,
            "sha256": _sha256(archive_path),
        },
        "generator": {"module": generate.__module__, "source_sha256": _sha256(generator_path)},
        "generator_contract_sha256": _canonical_digest([row["spec"] for row in plan]),
        "row_contract_sha256": _canonical_digest(plan),
        "overlap_proof": overlap,
        "comparators": comparator_bindings,
        "encryption": {"format": "age", "recipient": recipient, "plaintext_persisted": False},
        "rows": [{key: row[key] for key in (*KEYS, "condition_id", "appearance_index")} for row in plan],
    }
    atomic_write_json(manifest_path, manifest)
    seal = {
        "schema": "frothseg.lamella-refine-confirmation-seal/v1",
        "state": "sealed-unspent",
        "archive_sha256": manifest["archive"]["sha256"],
        "manifest_sha256": _sha256(manifest_path),
        "comparators": comparator_bindings,
        "recipient": recipient,
        "candidate": None,
        "access_capability_sha256": None,
    }
    injected = {
        "seal_before_replace": "before_replace",
        "seal_after_replace": "after_replace",
    }.get(crash_at)
    atomic_write_json(seal_path, seal, crash_at=injected)
    if crash_at not in {None, "seal_before_replace", "seal_after_replace"}:
        raise ValueError(f"unknown seal crash hook: {crash_at}")
    return manifest


def create_and_seal_confirmation(output: Path) -> dict:
    """Production builder with no injectable policy, crypto, data, or bindings."""

    return _create_and_seal_confirmation_impl(output)


def _test_create_and_seal_confirmation(
    output: Path,
    *,
    rows: Sequence[dict] | None = None,
    materializer: Callable = _default_materializer,
    binding_resolver: FixtureBindingResolver,
    crypto: TestCrypto,
    storage_policy: StoragePolicy,
    crash_at: str | None = None,
) -> dict:
    if "PYTEST_CURRENT_TEST" not in os.environ or not storage_policy.test_only:
        raise RuntimeError("fixture confirmation builder is test-only")
    return _create_and_seal_confirmation_impl(
        output,
        rows=rows,
        materializer=materializer,
        binding_resolver=binding_resolver,
        crypto=crypto,
        recipient=crypto.recipient,
        storage_policy=storage_policy,
        crash_at=crash_at,
    )


def read_confirmation_state(output: Path) -> dict:
    path = Path(output) / SEAL_NAME
    if not path.is_file():
        raise RuntimeError("confirmation seal is missing")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError("confirmation seal is malformed") from error
    if document.get("state") not in {"sealed-unspent", "spent"}:
        raise RuntimeError("confirmation seal state is invalid")
    return document


def verify_sealed_surface(output: Path) -> dict:
    output = Path(output)
    seal = read_confirmation_state(output)
    manifest_path = output / MANIFEST_NAME
    archive_path = output / ARCHIVE_NAME
    if not manifest_path.is_file() or _sha256(manifest_path) != seal.get("manifest_sha256"):
        raise RuntimeError("confirmation manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not archive_path.is_file() or _sha256(archive_path) != seal.get("archive_sha256"):
        raise RuntimeError("confirmation archive digest mismatch")
    if manifest.get("archive", {}).get("sha256") != seal.get("archive_sha256"):
        raise RuntimeError("confirmation archive binding mismatch")
    if manifest.get("comparators") != seal.get("comparators"):
        raise RuntimeError("confirmation comparator seal mismatch")
    if manifest.get("row_contract_sha256") != _canonical_digest(confirmation_plan()):
        raise RuntimeError("confirmation canonical row contract mismatch")
    if manifest.get("encryption", {}).get("recipient") != seal.get("recipient"):
        raise RuntimeError("confirmation encryption recipient mismatch")
    return {"seal": seal, "manifest": manifest}


def _n3_code_hashes() -> dict[str, str]:
    folder = Path(__file__).resolve().parent
    paths = {
        **{
            name: folder / name
            for name in (
                "PREREGISTRATION.md",
                "admission.py",
                "experiment.py",
                "evaluator.py",
                "model.py",
                "oracle.py",
                "protocol.py",
                "training.py",
                "working_data.py",
            )
        },
        "froth_gen.py": PIPELINE / "fslab/science/froth_gen.py",
        "data_cache.py": PIPELINE / "fslab/learning/data_cache.py",
        "multitask_models.py": PIPELINE / "fslab/learning/multitask_models.py",
        "segment.py": PIPELINE / "fslab/science/segment.py",
        "cellpose_sam.py": PIPELINE / "fslab/foundation/cellpose_sam.py",
    }
    return {name: _sha256(path) for name, path in paths.items()}


def record_oracle_evidence(output: Path, report: Mapping) -> dict:
    """Persist one immutable, input-bound mechanism verdict."""

    output = Path(output)
    verified = verify_sealed_surface(output)
    if (output / ORACLE_SEAL_NAME).exists():
        raise RuntimeError("oracle evidence is already frozen")
    from .admission import mechanism_admission
    from .model import CALIBRATION_GRID
    from .working_data import SOURCE_CONTRACT_SHA256, verify_working_cache

    document = dict(report)
    recomputed = mechanism_admission(document.get("baseline", {}), document.get("oracle", {}))
    configuration = document.get("configuration")
    expected_base_hashes = [
        "996d4d911724d59287ceb084273559028276895973f9c4aa94682002eed7dba8",
        "d9b4ef87ac34da77bd9737e798602908b0724267901361d819318674cba2fafe",
        "2829f56c141ec86d98a905a6ff6ca92162e269dd4ba5719d70687bd505895c4e",
    ]
    working_manifest, _ = verify_working_cache(output)
    if (
        document.get("admission") != recomputed
        or not recomputed.get("passed")
        or document.get("surface")
        != "calibration representatives only; confirmation archive remained encrypted and unopened"
        or not isinstance(configuration, dict)
        or set(configuration) != set(CALIBRATION_GRID)
        or any(configuration[name] not in CALIBRATION_GRID[name] for name in CALIBRATION_GRID)
        or document.get("base_member_hashes") != expected_base_hashes
        or document.get("cache", {}).get("sha256") != working_manifest["archive"]["sha256"]
        or document.get("cache", {}).get("path") != working_manifest["archive"]["path"]
        or document.get("cache", {}).get("source_contract_sha256") != SOURCE_CONTRACT_SHA256
        or document.get("cache", {}).get("working_contract_sha256")
        != working_manifest["working_contract_sha256"]
    ):
        raise RuntimeError("failed oracle evidence cannot authorize CUDA")
    document["confirmation_seal_sha256"] = _sha256(output / SEAL_NAME)
    document["comparators"] = verified["seal"]["comparators"]
    document["code_sha256"] = _n3_code_hashes()
    atomic_write_json(output / ORACLE_REPORT_NAME, document)
    receipt = {
        "schema": "frothseg.lamella-refine-oracle-seal/v1",
        "report_sha256": _sha256(output / ORACLE_REPORT_NAME),
        "confirmation_seal_sha256": document["confirmation_seal_sha256"],
        "code_sha256": document["code_sha256"],
    }
    atomic_write_json(output / ORACLE_SEAL_NAME, receipt)
    return document


def verify_oracle_evidence(output: Path) -> dict:
    from .working_data import SOURCE_CONTRACT_SHA256, verify_working_cache

    output = Path(output)
    report_path = output / ORACLE_REPORT_NAME
    receipt_path = output / ORACLE_SEAL_NAME
    if not report_path.is_file() or not receipt_path.is_file():
        raise RuntimeError("authenticated passed oracle evidence is required before CUDA")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    verified = verify_sealed_surface(output)
    working_manifest, _ = verify_working_cache(output)
    expected_seal_hash = _sha256(output / SEAL_NAME)
    if (
        receipt.get("report_sha256") != _sha256(report_path)
        or receipt.get("confirmation_seal_sha256") != expected_seal_hash
        or report.get("confirmation_seal_sha256") != expected_seal_hash
        or report.get("code_sha256") != _n3_code_hashes()
        or receipt.get("code_sha256") != _n3_code_hashes()
        or report.get("comparators") != verified["seal"]["comparators"]
        or report.get("cache", {}).get("sha256") != working_manifest["archive"]["sha256"]
        or report.get("cache", {}).get("source_contract_sha256") != SOURCE_CONTRACT_SHA256
        or not report.get("admission", {}).get("passed")
    ):
        raise RuntimeError("oracle evidence is failed, stale, or tampered")
    return report


def record_development_evidence(output: Path, arms: Mapping[str, Sequence[Mapping]]) -> dict:
    """Recompute and freeze the development admission from canonical paired rows."""

    from .admission import build_paired_evaluation, development_admission

    output = Path(output)
    verified = verify_sealed_surface(output)
    candidate = canonical_candidate_binding(output)
    if (output / DEVELOPMENT_SEAL_NAME).exists():
        raise RuntimeError("development evidence is already frozen")
    paired = build_paired_evaluation(arms, split="validation", output=output)
    verdict = development_admission(paired)
    if not verdict.get("passed"):
        raise RuntimeError("failed development evidence cannot authorize confirmation burn")
    document = {
        "schema": "frothseg.lamella-refine-development-evidence/v1",
        "candidate": candidate,
        "comparators": verified["seal"]["comparators"],
        "surface_input_sha256": paired.input_sha256,
        "admission": verdict,
        "rows": {name: [dict(row) for row in paired.rows[name]] for name in paired.rows},
        "code_sha256": _n3_code_hashes(),
    }
    atomic_write_json(output / DEVELOPMENT_REPORT_NAME, document)
    receipt = {
        "schema": "frothseg.lamella-refine-development-seal/v1",
        "report_sha256": _sha256(output / DEVELOPMENT_REPORT_NAME),
        "candidate": candidate,
        "comparators": verified["seal"]["comparators"],
        "code_sha256": document["code_sha256"],
    }
    atomic_write_json(output / DEVELOPMENT_SEAL_NAME, receipt)
    return document


def verify_development_evidence(
    output: Path,
    candidate: Mapping,
    comparators: Mapping,
) -> dict:
    from .admission import build_paired_evaluation, development_admission

    output = Path(output)
    report_path = output / DEVELOPMENT_REPORT_NAME
    receipt_path = output / DEVELOPMENT_SEAL_NAME
    if not report_path.is_file() or not receipt_path.is_file():
        raise RuntimeError("authenticated passed development evidence is required before burn")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    paired = build_paired_evaluation(report.get("rows", {}), split="validation", output=output)
    verdict = development_admission(paired)
    if (
        receipt.get("report_sha256") != _sha256(report_path)
        or receipt.get("candidate") != candidate
        or report.get("candidate") != candidate
        or receipt.get("comparators") != comparators
        or report.get("comparators") != comparators
        or receipt.get("code_sha256") != _n3_code_hashes()
        or report.get("code_sha256") != _n3_code_hashes()
        or report.get("surface_input_sha256") != paired.input_sha256
        or report.get("admission") != verdict
        or not verdict.get("passed")
    ):
        raise RuntimeError("development evidence is failed, stale, or tampered")
    return report


def require_sealed_before_cuda(output: Path) -> dict:
    verified = verify_sealed_surface(output)
    current = canonical_comparator_bindings()
    if current != verified["seal"].get("comparators"):
        raise RuntimeError("comparator binding drifted after confirmation sealing")
    verify_oracle_evidence(output)
    return verified["seal"]


def _burn_confirmation_impl(
    output: Path,
    *,
    identity: Path,
    binding_resolver: Callable[[], dict] = canonical_comparator_bindings,
    candidate_resolver: Callable[[Path], dict] = canonical_candidate_binding,
    crypto=None,
    storage_policy: StoragePolicy | None = None,
    development_verifier: Callable[[Path, Mapping, Mapping], None] | None = None,
    crash_at: str | None = None,
) -> BurnResult:
    policy = storage_policy or StoragePolicy.production()
    output = policy.validate_output(Path(output))
    if binding_resolver is not canonical_comparator_bindings and not (
        policy.test_only and isinstance(binding_resolver, FixtureBindingResolver)
    ):
        raise RuntimeError("only canonical comparator binding is allowed")
    if candidate_resolver is not canonical_candidate_binding and not (
        policy.test_only and isinstance(candidate_resolver, FixtureCandidateResolver)
    ):
        raise RuntimeError("only canonical candidate binding is allowed")
    crypto = crypto or AgeCrypto()
    lock_path = output / "confirmation-g3.burn.lock"
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError("confirmation burn is locked or already in progress") from error
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode())
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    try:
        verified = verify_sealed_surface(output)
        seal = verified["seal"]
        if seal["state"] == "spent":
            raise RuntimeError("confirmation surface is already spent")
        if crypto.recipient_for_identity(Path(identity)) != seal["recipient"]:
            raise RuntimeError("confirmation age identity does not match the sealed recipient")
        try:
            current_comparators = binding_resolver()
        except Exception as error:
            raise RuntimeError(f"comparator artifact binding is invalid: {error}") from error
        if current_comparators != seal["comparators"]:
            raise RuntimeError("comparator artifact binding changed after seal")
        candidate = candidate_resolver(output)
        verifier = development_verifier or verify_development_evidence
        verifier(output, candidate, current_comparators)
        capability = secrets.token_urlsafe(32)
        spent = {
            **seal,
            "state": "spent",
            "candidate": candidate,
            "access_capability_sha256": hashlib.sha256(capability.encode()).hexdigest(),
        }
        injected = {
            "burn_before_replace": "before_replace",
            "burn_after_replace": "after_replace",
        }.get(crash_at)
        if crash_at not in {None, "burn_before_replace", "burn_after_replace"}:
            raise ValueError(f"unknown burn crash hook: {crash_at}")
        atomic_write_json(
            output / SEAL_NAME,
            spent,
            crash_at=injected,
            forbid_spent_reopen=True,
        )
        return BurnResult(state="spent", capability=capability)
    finally:
        lock_path.unlink(missing_ok=True)


def burn_confirmation(output: Path, *, identity: Path) -> BurnResult:
    """Production burn with canonical paths, age crypto, and authenticated evidence only."""

    return _burn_confirmation_impl(output, identity=identity)


def _test_burn_confirmation(
    output: Path,
    *,
    identity: Path,
    binding_resolver: FixtureBindingResolver,
    candidate_resolver: FixtureCandidateResolver,
    crypto: TestCrypto,
    storage_policy: StoragePolicy,
    development_verifier: Callable[[Path, Mapping, Mapping], None],
    crash_at: str | None = None,
) -> BurnResult:
    if "PYTEST_CURRENT_TEST" not in os.environ or not storage_policy.test_only:
        raise RuntimeError("fixture confirmation burn is test-only")
    return _burn_confirmation_impl(
        output,
        identity=identity,
        binding_resolver=binding_resolver,
        candidate_resolver=candidate_resolver,
        crypto=crypto,
        storage_policy=storage_policy,
        development_verifier=development_verifier,
        crash_at=crash_at,
    )


def validate_spent_capability(
    output: Path,
    capability: str,
    *,
    require_unclaimed: bool = False,
) -> dict:
    verified = verify_sealed_surface(output)
    seal = verified["seal"]
    if seal["state"] != "spent":
        raise RuntimeError("confirmation archive cannot be opened before the spent transition")
    if hashlib.sha256(capability.encode()).hexdigest() != seal.get("access_capability_sha256"):
        raise RuntimeError("confirmation access capability mismatch")
    if require_unclaimed and seal.get("access_claimed") is True:
        raise RuntimeError("confirmation archive access has already been consumed")
    return verified


def verify_confirmation_access(output: Path) -> dict:
    """Authenticate the permanent access receipt against the spent ledger.

    Result writers can call this after the guarded read to bind their evidence to
    the exact one-use transition.  The ledger marker remains authoritative even
    if the receipt is subsequently removed, so deletion can never re-enable a
    second decrypt.
    """

    output = Path(output)
    verified = verify_sealed_surface(output)
    seal = verified["seal"]
    receipt_path = output / "confirmation-g3.accessed.json"
    if seal.get("state") != "spent" or seal.get("access_claimed") is not True:
        raise RuntimeError("confirmation archive access has not been claimed")
    if not receipt_path.is_file():
        raise RuntimeError("confirmation access receipt is missing")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected = {
        "schema": "frothseg.lamella-refine-confirmation-access/v1",
        "state": "access-claimed",
        "archive_sha256": seal.get("archive_sha256"),
        "capability_sha256": seal.get("access_capability_sha256"),
        "candidate": seal.get("candidate"),
    }
    if (
        seal.get("access_receipt_sha256") != _sha256(receipt_path)
        or {key: receipt.get(key) for key in expected} != expected
    ):
        raise RuntimeError("confirmation access receipt differs from the spent ledger")
    return receipt


def _guarded_open_confirmation_impl(
    output: Path,
    *,
    capability: str,
    identity: Path,
    crypto=None,
    storage_policy: StoragePolicy | None = None,
    crash_at: str | None = None,
) -> dict[str, np.ndarray]:
    policy = storage_policy or StoragePolicy.production()
    output = policy.validate_output(Path(output))
    verified = validate_spent_capability(output, capability, require_unclaimed=True)
    crypto = crypto or AgeCrypto()
    if crypto.recipient_for_identity(Path(identity)) != verified["seal"]["recipient"]:
        raise RuntimeError("confirmation age identity mismatch")
    receipt = output / "confirmation-g3.accessed.json"
    lock = output / "confirmation-g3.access.lock"
    capability_sha256 = hashlib.sha256(capability.encode()).hexdigest()
    receipt_document = {
        "schema": "frothseg.lamella-refine-confirmation-access/v1",
        "state": "access-claimed",
        "archive_sha256": verified["seal"]["archive_sha256"],
        "capability_sha256": capability_sha256,
        "candidate": verified["seal"].get("candidate"),
    }
    receipt_payload = (json.dumps(receipt_document, indent=2, sort_keys=True) + "\n").encode()
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0))
    except FileExistsError as error:
        raise RuntimeError("confirmation archive access has already been consumed") from error
    try:
        os.write(lock_fd, b"access-claim\n")
        os.fsync(lock_fd)
    finally:
        os.close(lock_fd)
    _fsync_parent(lock)
    claim_committed = False
    try:
        # Recheck under the exclusive claim before committing the irreversible ledger marker.
        verified = validate_spent_capability(output, capability, require_unclaimed=True)
        claimed_seal = {
            **verified["seal"],
            "access_claimed": True,
            "access_receipt_sha256": hashlib.sha256(receipt_payload).hexdigest(),
        }
        atomic_write_json(output / SEAL_NAME, claimed_seal, forbid_spent_reopen=True)
        claim_committed = True
        if crash_at == "access_after_ledger":
            raise RuntimeError("injected-access-after-ledger")
        if crash_at not in {None, "access_after_ledger"}:
            raise ValueError(f"unknown access crash hook: {crash_at}")
        try:
            fd = os.open(
                receipt,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
            )
        except FileExistsError as error:
            raise RuntimeError("confirmation archive access receipt already exists") from error
        try:
            os.write(fd, receipt_payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        _fsync_parent(receipt)
    finally:
        if not claim_committed:
            lock.unlink(missing_ok=True)
    verify_confirmation_access(output)
    # Read and hash the same descriptor bytes that are decrypted; no verify/open path race.
    with (output / ARCHIVE_NAME).open("rb") as stream:
        ciphertext = stream.read()
    if hashlib.sha256(ciphertext).hexdigest() != verified["seal"]["archive_sha256"]:
        raise RuntimeError("confirmation encrypted archive changed during guarded access")
    plaintext = crypto.decrypt(ciphertext, identity=Path(identity))
    with np.load(io.BytesIO(plaintext), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def guarded_open_confirmation(
    output: Path,
    *,
    capability: str,
    identity: Path,
) -> dict[str, np.ndarray]:
    """Production one-use decryptor without injectable policy or crypto."""

    return _guarded_open_confirmation_impl(output, capability=capability, identity=identity)


def _test_guarded_open_confirmation(
    output: Path,
    *,
    capability: str,
    identity: Path,
    crypto: TestCrypto,
    storage_policy: StoragePolicy,
    crash_at: str | None = None,
) -> dict[str, np.ndarray]:
    if "PYTEST_CURRENT_TEST" not in os.environ or not storage_policy.test_only:
        raise RuntimeError("fixture confirmation reader is test-only")
    return _guarded_open_confirmation_impl(
        output,
        capability=capability,
        identity=identity,
        crypto=crypto,
        storage_policy=storage_policy,
        crash_at=crash_at,
    )


def assert_promotable(
    verdict: Mapping,
    *,
    reserve_owner: str,
    requested_reserve: str | None = None,
) -> None:
    if not verdict.get("passed"):
        raise RuntimeError("LamellaRefine is not admitted and cannot be promoted")
    if requested_reserve == "l2" or reserve_owner != "l2":
        raise RuntimeError("generation-2 l2 is N2-owned and cannot be assigned to LamellaRefine")
