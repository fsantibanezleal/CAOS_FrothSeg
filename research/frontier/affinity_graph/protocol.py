"""Generation-5 custody, evidence, and permanent single-use protocol."""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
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
from research.frontier.instance_vector.protocol import confirmation_plan as n4_confirmation_plan  # noqa: E402
from research.frontier.lamella_refine.protocol import (  # noqa: E402
    AgeCrypto,
    TestCrypto,
    atomic_write_json,
    canonical_comparator_bindings,
    confirmation_plan as n3_confirmation_plan,
)

CONDITIONS = 16
GROUPS_PER_CONDITION = 8
APPEARANCES_PER_GROUP = 2
GROUP_COUNT = CONDITIONS * GROUPS_PER_CONDITION
SAMPLE_COUNT = GROUP_COUNT * APPEARANCES_PER_GROUP
IMAGE_SIZE = 192
GEOMETRY_SEED_BASE = 7_000_000
SOURCE_ID = "frothseg-synthetic-v5-confirmation"
ARCHIVE_NAME = "confirmation-g5.npz.age"
MANIFEST_NAME = "confirmation-g5.manifest.json"
SEAL_NAME = "confirmation-g5.seal.json"
ORACLE_NAME = "oracle-diagnostic.json"
ORACLE_SEAL_NAME = "oracle-diagnostic.seal.json"
DEVELOPMENT_NAME = "development-admission.json"
DEVELOPMENT_SEAL_NAME = "development-admission.seal.json"
ACCESS_NAME = "confirmation-g5.access.json"
ACCESS_LOCK = "confirmation-g5.access.lock"
KEYS = ("sample_id", "group_id", "geometry_seed", "appearance_seed")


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
        return cls(Path(root), Path(root) / "temp", True)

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
                or training.parent.name != "_Training"
                or temporary.name != "FrothSeg"
                or temporary.parent.name != "_Temp"
            ):
                raise RuntimeError("N5 roots must resolve under the designated E-drive roots")
            expected = (training / "n5-affinity-graph").resolve()
        if output != expected:
            raise RuntimeError(f"N5 output must resolve exactly to {expected}")
        return output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _row(sample) -> dict:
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
    rows = []
    for condition_index, condition in enumerate(_condition_specs()):
        for group_index in range(GROUPS_PER_CONDITION):
            samples = _group_samples(
                condition=condition,
                group_id=f"syn5-{condition.name}-g{group_index:02d}",
                geometry_seed=GEOMETRY_SEED_BASE + condition_index * 10_000 + group_index * 100,
                split="confirmation",
                latent_index=group_index,
                image_size=IMAGE_SIZE,
                appearance_variants=APPEARANCES_PER_GROUP,
                source_id=SOURCE_ID,
            )
            rows.extend(_row(sample) for sample in samples)
    return rows


def _sets(rows: Iterable[dict]) -> dict[str, set]:
    materialized = list(rows)
    return {key: {row[key] for row in materialized} for key in KEYS}


def protected_key_sets() -> dict[str, dict[str, set]]:
    return {
        "working": _sets(_row(sample) for sample in learned_dataset_matrix()),
        "reserve_g1": _sets(_row(sample) for sample in reserve_dataset_matrix()),
        "reserve_g2": _sets(_row(sample) for sample in reserve_g2_matrix()),
        "confirmation_g3": _sets(n3_confirmation_plan()),
        "confirmation_g4": _sets(n4_confirmation_plan()),
    }


def _validate_plan(rows: Sequence[dict]) -> dict:
    if len(rows) != SAMPLE_COUNT or _digest(rows) != _digest(confirmation_plan()):
        raise ValueError("generation-5 rows differ from the canonical plan")
    if len({row["sample_id"] for row in rows}) != SAMPLE_COUNT:
        raise ValueError("generation-5 sample ids are not unique")
    if len({row["group_id"] for row in rows}) != GROUP_COUNT:
        raise ValueError("generation-5 group count is invalid")
    candidate = _sets(rows)
    overlaps = {}
    protected_digests = {}
    for surface, keys in protected_key_sets().items():
        overlaps[surface] = {}
        protected_digests[surface] = {}
        for key in KEYS:
            common = sorted(candidate[key] & keys[key])
            overlaps[surface][key] = common[:10]
            protected_digests[surface][key] = _digest(sorted(keys[key]))
            if common:
                raise ValueError(f"generation 5 overlaps {surface} on {key}")
    return {
        "passed": True,
        "keys": list(KEYS),
        "candidate_digests": {key: _digest(sorted(candidate[key])) for key in KEYS},
        "protected_digests": protected_digests,
        "overlaps": overlaps,
    }


def _materialize(rows: Sequence[dict], image_size: int) -> tuple[np.ndarray, np.ndarray]:
    images = np.empty((len(rows), image_size, image_size), np.uint8)
    labels = np.empty((len(rows), image_size, image_size), np.uint16)
    for index, row in enumerate(rows):
        scene = generate(FrothSpec(**row["spec"]))
        images[index] = np.round(scene["image"] * 255).astype(np.uint8)
        labels[index] = scene["labels"].astype(np.uint16)
    return images, labels


def _archive(rows: Sequence[dict], images: np.ndarray, labels: np.ndarray) -> bytes:
    expected = (SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE)
    if images.shape != expected or labels.shape != expected:
        raise ValueError("generation-5 materializer shape mismatch")
    if images.dtype != np.uint8 or labels.dtype != np.uint16:
        raise ValueError("generation-5 materializer dtype mismatch")
    stream = io.BytesIO()
    np.savez_compressed(
        stream,
        images=images,
        labels=labels,
        sample_ids=np.asarray([row["sample_id"] for row in rows]),
        group_ids=np.asarray([row["group_id"] for row in rows]),
        conditions=np.asarray([row["condition_id"] for row in rows]),
        appearance_indices=np.asarray([row["appearance_index"] for row in rows], np.int16),
    )
    return stream.getvalue()


def _create_and_seal(
    output: Path,
    *,
    policy: StoragePolicy,
    crypto,
    materializer: Callable = _materialize,
    binding_resolver: Callable = canonical_comparator_bindings,
) -> dict:
    output = policy.validate_output(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / SEAL_NAME).is_file():
        return verify_sealed_surface(output)["manifest"]
    if any((output / name).exists() for name in (ARCHIVE_NAME, MANIFEST_NAME)):
        raise RuntimeError("partial generation-5 surface already exists")
    if not policy.test_only and isinstance(crypto, TestCrypto):
        raise RuntimeError("fixture crypto is forbidden in production")
    recipient = crypto.recipient if policy.test_only else os.environ.get("CAOS_CONFIRMATION_AGE_RECIPIENT")
    if not recipient:
        raise RuntimeError("CAOS_CONFIRMATION_AGE_RECIPIENT is required")
    rows = confirmation_plan()
    overlap = _validate_plan(rows)
    images, labels = materializer(rows, IMAGE_SIZE)
    plaintext = _archive(rows, images, labels)
    del images, labels
    archive_path = output / ARCHIVE_NAME
    temporary = archive_path.with_name(f"{archive_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        crypto.encrypt(plaintext, recipient=recipient, output=temporary)
        plaintext = b""
        os.replace(temporary, archive_path)
    finally:
        plaintext = b""
        temporary.unlink(missing_ok=True)
    comparators = binding_resolver()
    manifest = {
        "schema": "frothseg.affinity-graph-confirmation-manifest/v1",
        "source_id": SOURCE_ID,
        "sample_count": SAMPLE_COUNT,
        "group_count": GROUP_COUNT,
        "condition_count": CONDITIONS,
        "groups_per_condition": GROUPS_PER_CONDITION,
        "appearances_per_group": APPEARANCES_PER_GROUP,
        "image_size": IMAGE_SIZE,
        "geometry_seed_base": GEOMETRY_SEED_BASE,
        "archive": {
            "path": ARCHIVE_NAME,
            "bytes": archive_path.stat().st_size,
            "sha256": _sha256(archive_path),
        },
        "row_contract_sha256": _digest(rows),
        "generator_contract_sha256": _digest([row["spec"] for row in rows]),
        "overlap_proof": overlap,
        "comparators": comparators,
        "encryption": {"format": "age", "recipient": recipient, "plaintext_persisted": False},
        "rows": [
            {key: row[key] for key in (*KEYS, "condition_id", "appearance_index")}
            for row in rows
        ],
    }
    atomic_write_json(output / MANIFEST_NAME, manifest)
    seal = {
        "schema": "frothseg.affinity-graph-confirmation-seal/v1",
        "state": "sealed-unspent",
        "archive_sha256": manifest["archive"]["sha256"],
        "manifest_sha256": _sha256(output / MANIFEST_NAME),
        "comparators": comparators,
        "recipient": recipient,
        "capability_sha256": None,
        "access_claimed": False,
    }
    atomic_write_json(output / SEAL_NAME, seal)
    return manifest


def create_and_seal_confirmation(output: Path) -> dict:
    return _create_and_seal(output, policy=StoragePolicy.production(), crypto=AgeCrypto())


def _test_create_and_seal(output: Path, *, policy, crypto, materializer, binding_resolver) -> dict:
    if "PYTEST_CURRENT_TEST" not in os.environ or not policy.test_only:
        raise RuntimeError("fixture generation builder is pytest-only")
    return _create_and_seal(
        output,
        policy=policy,
        crypto=crypto,
        materializer=materializer,
        binding_resolver=binding_resolver,
    )


def read_state(output: Path) -> dict:
    path = Path(output) / SEAL_NAME
    if not path.is_file():
        raise RuntimeError("generation-5 seal is missing")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("state") not in {"sealed-unspent", "spent"}:
        raise RuntimeError("generation-5 state is invalid")
    return document


def verify_sealed_surface(output: Path) -> dict:
    output = Path(output)
    seal = read_state(output)
    manifest_path = output / MANIFEST_NAME
    archive_path = output / ARCHIVE_NAME
    if not manifest_path.is_file() or _sha256(manifest_path) != seal.get("manifest_sha256"):
        raise RuntimeError("generation-5 manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not archive_path.is_file() or _sha256(archive_path) != seal.get("archive_sha256"):
        raise RuntimeError("generation-5 archive digest mismatch")
    if manifest.get("row_contract_sha256") != _digest(confirmation_plan()):
        raise RuntimeError("generation-5 row contract mismatch")
    if manifest.get("comparators") != seal.get("comparators"):
        raise RuntimeError("generation-5 comparator binding mismatch")
    return {"seal": seal, "manifest": manifest}


def code_hashes() -> dict[str, str]:
    folder = Path(__file__).parent
    return {
        path.name: _sha256(path)
        for path in sorted(folder.glob("*.py"))
        if not path.name.startswith("test_") and path.is_file()
    } | {"PREREGISTRATION.md": _sha256(folder / "PREREGISTRATION.md")}


def record_oracle(output: Path, report: Mapping) -> dict:
    from .admission import mechanism_admission

    output = Path(output)
    verified = verify_sealed_surface(output)
    if (output / ORACLE_SEAL_NAME).exists():
        raise RuntimeError("N5 oracle evidence is already frozen")
    document = dict(report)
    recomputed = mechanism_admission(document.get("baseline", {}), document.get("oracle", {}))
    if document.get("admission") != recomputed or not recomputed["passed"]:
        raise RuntimeError("failed N5 oracle cannot authorize CUDA")
    document.update(
        confirmation_seal_sha256=_sha256(output / SEAL_NAME),
        comparators=verified["seal"]["comparators"],
        code_sha256=code_hashes(),
    )
    atomic_write_json(output / ORACLE_NAME, document)
    atomic_write_json(
        output / ORACLE_SEAL_NAME,
        {
            "schema": "frothseg.affinity-graph-oracle-seal/v1",
            "report_sha256": _sha256(output / ORACLE_NAME),
            "confirmation_seal_sha256": document["confirmation_seal_sha256"],
            "code_sha256": document["code_sha256"],
        },
    )
    return document


def verify_oracle(output: Path) -> dict:
    output = Path(output)
    report_path = output / ORACLE_NAME
    seal_path = output / ORACLE_SEAL_NAME
    if not report_path.is_file() or not seal_path.is_file():
        raise RuntimeError("authenticated passed N5 oracle is required before CUDA")
    report = json.loads(report_path.read_text())
    seal = json.loads(seal_path.read_text())
    if (
        seal.get("report_sha256") != _sha256(report_path)
        or report.get("confirmation_seal_sha256") != _sha256(output / SEAL_NAME)
        or report.get("code_sha256") != code_hashes()
        or not report.get("admission", {}).get("passed")
    ):
        raise RuntimeError("N5 oracle evidence is stale or tampered")
    return report


def record_development(output: Path, document: Mapping) -> dict:
    output = Path(output)
    if (output / DEVELOPMENT_SEAL_NAME).exists():
        raise RuntimeError("N5 development evidence is already frozen")
    if not document.get("admission", {}).get("passed"):
        raise RuntimeError("failed N5 development cannot authorize confirmation")
    payload = {**document, "code_sha256": code_hashes()}
    atomic_write_json(output / DEVELOPMENT_NAME, payload)
    atomic_write_json(
        output / DEVELOPMENT_SEAL_NAME,
        {
            "schema": "frothseg.affinity-graph-development-seal/v1",
            "report_sha256": _sha256(output / DEVELOPMENT_NAME),
        },
    )
    return payload


def burn_confirmation(output: Path, *, identity: Path, crypto=None) -> str:
    output = Path(output)
    seal = verify_sealed_surface(output)["seal"]
    if seal["state"] != "sealed-unspent":
        raise RuntimeError("generation 5 is already spent")
    development_path = output / DEVELOPMENT_NAME
    development_seal = output / DEVELOPMENT_SEAL_NAME
    if not development_path.is_file() or not development_seal.is_file():
        raise RuntimeError("passed development evidence is required")
    receipt = json.loads(development_seal.read_text())
    if receipt.get("report_sha256") != _sha256(development_path):
        raise RuntimeError("development evidence digest mismatch")
    crypto = crypto or AgeCrypto()
    if crypto.recipient_for_identity(identity) != seal["recipient"]:
        raise RuntimeError("identity does not match generation-5 recipient")
    capability = secrets.token_hex(32)
    spent = {
        **seal,
        "state": "spent",
        "capability_sha256": hashlib.sha256(capability.encode()).hexdigest(),
    }
    atomic_write_json(output / SEAL_NAME, spent, forbid_spent_reopen=True)
    return capability


def open_confirmation(output: Path, *, identity: Path, capability: str, crypto=None) -> dict[str, np.ndarray]:
    """Claim access permanently before decrypting the generation-5 archive."""

    output = Path(output)
    seal = verify_sealed_surface(output)["seal"]
    capability_sha256 = hashlib.sha256(capability.encode()).hexdigest()
    if seal["state"] != "spent" or capability_sha256 != seal.get("capability_sha256"):
        raise RuntimeError("invalid spent capability")
    if seal.get("access_claimed") or (output / ACCESS_LOCK).exists() or (output / ACCESS_NAME).exists():
        raise RuntimeError("generation-5 plaintext access was already claimed")
    lock_descriptor = os.open(output / ACCESS_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(lock_descriptor, b"access-claim\n")
        os.fsync(lock_descriptor)
    finally:
        os.close(lock_descriptor)
    receipt = {
        "schema": "frothseg.affinity-graph-confirmation-access/v1",
        "state": "claimed",
        "archive_sha256": seal["archive_sha256"],
        "capability_sha256": capability_sha256,
    }
    atomic_write_json(output / ACCESS_NAME, receipt)
    claimed = {**seal, "access_claimed": True, "access_receipt_sha256": _sha256(output / ACCESS_NAME)}
    atomic_write_json(output / SEAL_NAME, claimed, forbid_spent_reopen=True)
    crypto = crypto or AgeCrypto()
    if crypto.recipient_for_identity(identity) != claimed["recipient"]:
        raise RuntimeError("generation-5 identity mismatch")
    plaintext = crypto.decrypt((output / ARCHIVE_NAME).read_bytes(), identity=identity)
    with np.load(io.BytesIO(plaintext), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    plaintext = b""
    if arrays.get("images", np.empty(0)).shape != (SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError("generation-5 plaintext array contract mismatch")
    return arrays
