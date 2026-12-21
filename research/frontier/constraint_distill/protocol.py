"""Encrypted generation-9/10 custody with permanent one-use access."""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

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
from research.frontier.affinity_graph.protocol import confirmation_plan as n5_plan  # noqa: E402
from research.frontier.instance_vector.protocol import confirmation_plan as n4_plan  # noqa: E402
from research.frontier.lamella_refine.protocol import (  # noqa: E402
    AgeCrypto,
    TestCrypto,
    atomic_write_json,
    confirmation_plan as n3_plan,
)
from research.frontier.lamella_refine.protocol import canonical_comparator_bindings  # noqa: E402
from research.frontier.morph_affinity.protocol import (  # noqa: E402
    canonical_n5_binding,
    execution_closure_hashes,
)

from .mechanism import authorize_protected_design  # noqa: E402
from .protected_model import verify_identity  # noqa: E402

CONDITIONS = 16
GROUPS_PER_CONDITION = 8
APPEARANCES_PER_GROUP = 2
GROUP_COUNT = 128
SAMPLE_COUNT = 256
IMAGE_SIZE = 192
KEYS = ("sample_id", "group_id", "geometry_seed", "appearance_seed")
SURFACES = {
    "development": {
        "generation": 11,
        "source_id": "frothseg-synthetic-v11-development",
        "recipient_env": "CAOS_N11_DEVELOPMENT_AGE_RECIPIENT",
    },
    "confirmation": {
        "generation": 12,
        "source_id": "frothseg-synthetic-v12-confirmation",
        "recipient_env": "CAOS_N12_CONFIRMATION_AGE_RECIPIENT",
    },
}


@dataclass(frozen=True)
class StoragePolicy:
    training_root: Path
    temp_root: Path
    test_only: bool = False

    @classmethod
    def production(cls) -> "StoragePolicy":
        training, temporary = os.environ.get("CAOS_TRAINING_ROOT"), os.environ.get("CAOS_TEMP_ROOT")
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
            training, temporary = self.training_root.resolve(), self.temp_root.resolve()
            if (
                training.drive.casefold() != "e:" or temporary.drive.casefold() != "e:"
                or training.name != "FrothSeg" or training.parent.name != "_Training"
                or temporary.name != "FrothSeg" or temporary.parent.name != "_Temp"
            ):
                raise RuntimeError("N9 roots must resolve under the designated E-drive roots")
            expected = training / "n9-constraint-distill"
        if output != expected:
            raise RuntimeError(f"N9 output must resolve exactly to {expected}")
        return output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _names(surface: str) -> dict[str, str]:
    generation = SURFACES[surface]["generation"]
    prefix = f"{surface}-g{generation}"
    return {
        "archive": f"{prefix}.npz.age", "manifest": f"{prefix}.manifest.json",
        "seal": f"{prefix}.seal.json", "access": f"{prefix}.access.json",
        "lock": f"{prefix}.access.lock", "burn_lock": f"{prefix}.burn.lock",
    }


def _row(sample) -> dict:
    return {
        "sample_id": sample.record.sample_id, "group_id": sample.record.group_id,
        "condition_id": sample.condition_id, "appearance_index": int(sample.appearance_index),
        "geometry_seed": int(sample.spec.seed), "appearance_seed": int(sample.spec.appearance_seed),
        "split": str(sample.split), "source_id": sample.record.source_id, "spec": asdict(sample.spec),
    }


def create_surface_plan(surface: str, *, randbits: Callable[[int], int] = secrets.randbits) -> list[dict]:
    if surface not in SURFACES:
        raise ValueError("surface must be development or confirmation")
    contract = SURFACES[surface]
    rows, seeds, groups = [], set(), set()
    for condition in _condition_specs():
        for _ in range(GROUPS_PER_CONDITION):
            seed, entropy = randbits(63), randbits(128)
            while seed in seeds or seed + 2 >= 2**63:
                seed = randbits(63)
            group = f"syn{contract['generation']}-{condition.name}-{entropy:032x}"
            while group in groups:
                entropy = randbits(128)
                group = f"syn{contract['generation']}-{condition.name}-{entropy:032x}"
            seeds.add(seed)
            groups.add(group)
            rows.extend(
                _row(sample)
                for sample in _group_samples(
                    condition=condition, group_id=group, geometry_seed=seed, split=surface,
                    latent_index=len(groups) - 1, image_size=IMAGE_SIZE,
                    appearance_variants=APPEARANCES_PER_GROUP, source_id=contract["source_id"],
                )
            )
    return rows


def _sets(rows: Sequence[dict]) -> dict[str, set]:
    return {key: {row[key] for row in rows} for key in KEYS}


def _commitments(rows: Sequence[dict]) -> dict[str, list[str]]:
    return {
        key: sorted(hashlib.sha256(f"frothseg-n9/{key}/{value}".encode()).hexdigest() for value in _sets(rows)[key])
        for key in KEYS
    }


def _prior_sets() -> dict[str, dict[str, set]]:
    return {
        "working": _sets([_row(sample) for sample in learned_dataset_matrix()]),
        "generation1": _sets([_row(sample) for sample in reserve_dataset_matrix()]),
        "generation2": _sets([_row(sample) for sample in reserve_g2_matrix()]),
        "generation3": _sets(n3_plan()), "generation4": _sets(n4_plan()), "generation5": _sets(n5_plan()),
    }


def validate_plans(plans: Mapping[str, Sequence[dict]]) -> dict:
    if set(plans) != set(SURFACES):
        raise ValueError("generation 11 and generation 12 plans are both required")
    prior = _prior_sets()
    proofs = {}
    for surface, rows_value in plans.items():
        rows = list(rows_value)
        if len(rows) != SAMPLE_COUNT:
            raise ValueError(f"{surface} sample count is invalid")
        identities = _sets(rows)
        if any(len(identities[key]) != (GROUP_COUNT if key in {"group_id", "geometry_seed"} else SAMPLE_COUNT) for key in KEYS):
            raise ValueError(f"{surface} identity cardinality is invalid")
        if any(
            row.get("split") != surface or row.get("source_id") != SURFACES[surface]["source_id"]
            or row.get("spec", {}).get("seed") != row.get("geometry_seed")
            or row.get("spec", {}).get("appearance_seed") != row.get("appearance_seed")
            for row in rows
        ):
            raise ValueError(f"{surface} generator contract is invalid")
        if {row["condition_id"] for row in rows} != {value.name for value in _condition_specs()}:
            raise ValueError(f"{surface} condition matrix is incomplete")
        overlap = {}
        for name, old in prior.items():
            overlap[name] = {key: sorted(identities[key] & old[key])[:10] for key in KEYS}
            if any(overlap[name][key] for key in KEYS):
                raise ValueError(f"{surface} overlaps {name}")
        proofs[surface] = {"prior_zero_overlap": overlap}
    first, second = _sets(plans["development"]), _sets(plans["confirmation"])
    cross = {key: sorted(first[key] & second[key])[:10] for key in KEYS}
    if any(cross[key] for key in KEYS):
        raise ValueError("generation 11 overlaps generation 12")
    return {"passed": True, "generation6": "absent", "prior": proofs, "cross": cross}


def _materialize(rows: Sequence[dict], image_size: int) -> tuple[np.ndarray, np.ndarray]:
    images = np.empty((len(rows), image_size, image_size), np.uint8)
    labels = np.empty((len(rows), image_size, image_size), np.uint16)
    for index, row in enumerate(rows):
        scene = generate(FrothSpec(**row["spec"]))
        images[index] = np.round(scene["image"] * 255).astype(np.uint8)
        labels[index] = scene["labels"].astype(np.uint16)
    return images, labels


def _archive(rows: Sequence[dict], images: np.ndarray, labels: np.ndarray, cross: Mapping) -> bytes:
    expected = (SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE)
    if images.shape != expected or labels.shape != expected or images.dtype != np.uint8 or labels.dtype != np.uint16:
        raise ValueError("N9 materializer violates the protected array contract")
    stream = io.BytesIO()
    np.savez_compressed(
        stream, images=images, labels=labels,
        sample_ids=np.asarray([row["sample_id"] for row in rows]),
        group_ids=np.asarray([row["group_id"] for row in rows]),
        conditions=np.asarray([row["condition_id"] for row in rows]),
        appearance_indices=np.asarray([row["appearance_index"] for row in rows], np.int16),
        private_plan_json=np.asarray(json.dumps(rows, sort_keys=True, separators=(",", ":"))),
        cross_commitments_json=np.asarray(json.dumps(cross, sort_keys=True, separators=(",", ":"))),
    )
    return stream.getvalue()


def code_hashes() -> dict[str, str]:
    folder = Path(__file__).parent
    return {
        path.name: _sha256(path) for path in sorted(folder.glob("*.py"))
        if not path.name.startswith("test_") and path.name not in {"distiller.py", "mechanism.py", "experiment.py"}
    } | {
        "PREREGISTRATION.md": _sha256(folder / "PREREGISTRATION.md"),
        "PROTECTED_PROTOCOL.md": _sha256(folder / "PROTECTED_PROTOCOL.md"),
    }


def _frozen_candidate_binding(output: Path) -> dict:
    identity_path = output / "candidate-identity.json"
    seal_path = output / "candidate-identity.seal.json"
    if not identity_path.is_file() or not seal_path.is_file():
        raise RuntimeError("N9 frozen candidate identity is missing")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("identity_sha256") != _sha256(identity_path):
        raise RuntimeError("N9 frozen candidate identity digest mismatch")
    checkpoints = identity.get("checkpoints") or []
    for row in checkpoints:
        path = output / str(row.get("path", ""))
        if (
            not path.is_file()
            or path.parent.resolve() != output.resolve()
            or row.get("bytes") != path.stat().st_size
            or row.get("sha256") != _sha256(path)
        ):
            raise RuntimeError("N9 frozen checkpoint binding changed")
    return {
        "identity_sha256": _sha256(identity_path),
        "checkpoints": checkpoints,
        "mechanism_report_sha256": identity.get("mechanism_report_sha256"),
        "protected_model_code_sha256": identity.get("protected_model_code_sha256"),
    }


def canonical_bindings(output: Path, n8_output: Path) -> dict:
    del n8_output
    n5_output = output.parent / "n5-affinity-graph"
    n7_output = output.parent / "n7-morph-affinity"
    prior = {}
    for surface in ("development", "confirmation"):
        names = {
            "manifest": n7_output / f"{surface}-g{7 if surface == 'development' else 8}.manifest.json",
            "seal": n7_output / f"{surface}-g{7 if surface == 'development' else 8}.seal.json",
        }
        if not all(path.is_file() for path in names.values()):
            raise RuntimeError("N9 requires the retained N7 sealed-surface commitments")
        seal = json.loads(names["seal"].read_text(encoding="utf-8"))
        if seal.get("state") != "sealed-unspent":
            raise RuntimeError("N7 surfaces must remain sealed-unspent")
        prior[surface] = {key: _sha256(path) for key, path in names.items()}
    aborted = {}
    for name in (
        "development-g9.manifest.json",
        "development-g9.seal.json",
        "development-g9.npz.age",
        "confirmation-g10.manifest.json",
        "confirmation-g10.seal.json",
        "confirmation-g10.npz.age",
    ):
        path = output / name
        if not path.is_file():
            raise RuntimeError("N9 aborted protected evidence is missing")
        aborted[name] = _sha256(path)
    return {
        "candidate": _frozen_candidate_binding(output),
        "n5": canonical_n5_binding(n5_output),
        "comparators": canonical_comparator_bindings(),
        "execution_closure_sha256": execution_closure_hashes(),
        "n7_sealed_unspent_commitments": prior,
        "aborted_generation9_10_sha256": aborted,
    }


def _create_surfaces(
    output: Path, n8_output: Path, *, policy: StoragePolicy,
    cryptos: Mapping[str, object], materializer: Callable, binding_resolver: Callable,
) -> dict:
    output = policy.validate_output(output)
    authorize_protected_design(output, n8_output)
    verify_identity(output, n8_output)
    names = {surface: _names(surface) for surface in SURFACES}
    if all((output / names[surface]["seal"]).is_file() for surface in SURFACES):
        return verify_all(output, n8_output, binding_resolver=binding_resolver)
    if any((output / name).exists() for values in names.values() for key, name in values.items() if key != "burn_lock"):
        raise RuntimeError("partial N9 protected-surface state already exists")
    plans = {surface: create_surface_plan(surface) for surface in SURFACES}
    proof = validate_plans(plans)
    bindings = dict(binding_resolver(output, n8_output))
    closure = code_hashes()
    recipients = {}
    for surface in SURFACES:
        crypto = cryptos[surface]
        if not policy.test_only and isinstance(crypto, TestCrypto):
            raise RuntimeError("fixture crypto is forbidden in production")
        recipients[surface] = getattr(crypto, "recipient", None) if policy.test_only else os.environ.get(SURFACES[surface]["recipient_env"])
        if not recipients[surface]:
            raise RuntimeError(f"{SURFACES[surface]['recipient_env']} is required")
    if recipients["development"] == recipients["confirmation"]:
        raise RuntimeError("generation 11 and 12 require distinct age recipients")
    manifests = {}
    for surface in SURFACES:
        other = "confirmation" if surface == "development" else "development"
        images, labels = materializer(plans[surface], IMAGE_SIZE)
        plaintext = _archive(plans[surface], images, labels, _commitments(plans[other]))
        archive_path = output / names[surface]["archive"]
        temporary = archive_path.with_name(f"{archive_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
        try:
            cryptos[surface].encrypt(plaintext, recipient=recipients[surface], output=temporary)
            plaintext = b""
            os.replace(temporary, archive_path)
        finally:
            plaintext = b""
            temporary.unlink(missing_ok=True)
        manifest = {
            "schema": "frothseg.constraint-distill-surface/v1", "surface": surface,
            "generation": SURFACES[surface]["generation"], "source_id": SURFACES[surface]["source_id"],
            "sample_count": SAMPLE_COUNT, "group_count": GROUP_COUNT, "image_size": IMAGE_SIZE,
            "archive": {"path": names[surface]["archive"], "bytes": archive_path.stat().st_size, "sha256": _sha256(archive_path)},
            "row_contract_sha256": _digest(plans[surface]),
            "generator_contract_sha256": _digest([row["spec"] for row in plans[surface]]),
            "identity_commitments_sha256": _digest(_commitments(plans[surface])),
            "cross_identity_commitments_sha256": _digest(_commitments(plans[other])),
            "overlap_proof_sha256": _digest(proof), "bindings": bindings,
            "code_sha256": closure,
            "encryption": {"format": "age", "recipient": recipients[surface], "plaintext_persisted": False},
        }
        atomic_write_json(output / names[surface]["manifest"], manifest)
        atomic_write_json(
            output / names[surface]["seal"],
            {"schema": "frothseg.constraint-distill-surface-seal/v1", "surface": surface,
             "state": "sealed-unspent", "archive_sha256": manifest["archive"]["sha256"],
             "manifest_sha256": _sha256(output / names[surface]["manifest"]),
             "recipient": recipients[surface], "capability_sha256": None, "access_claimed": False},
        )
        manifests[surface] = manifest
    return {"manifests": manifests, "overlap_proof": proof}


def create_surfaces(output: Path, n8_output: Path) -> dict:
    return _create_surfaces(
        output, n8_output, policy=StoragePolicy.production(),
        cryptos={name: AgeCrypto() for name in SURFACES}, materializer=_materialize,
        binding_resolver=canonical_bindings,
    )


def _test_create_surfaces(output: Path, n8_output: Path, **kwargs) -> dict:
    if "PYTEST_CURRENT_TEST" not in os.environ or not kwargs["policy"].test_only:
        raise RuntimeError("fixture surface creation is pytest-only")
    return _create_surfaces(output, n8_output, **kwargs)


def verify_surface(output: Path, n8_output: Path, surface: str, *, binding_resolver=canonical_bindings) -> dict:
    names = _names(surface)
    seal_path, manifest_path, archive_path = (Path(output) / names[key] for key in ("seal", "manifest", "archive"))
    if not seal_path.is_file() or not manifest_path.is_file() or not archive_path.is_file():
        raise RuntimeError(f"{surface} protected surface is incomplete")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if seal.get("state") not in {"sealed-unspent", "spent"}:
        raise RuntimeError(f"{surface} state is invalid")
    if _sha256(manifest_path) != seal.get("manifest_sha256") or _sha256(archive_path) != seal.get("archive_sha256"):
        raise RuntimeError(f"{surface} protected digest mismatch")
    if {"rows", "spec", "geometry_seed", "appearance_seed"}.intersection(manifest):
        raise RuntimeError(f"{surface} manifest discloses private plan material")
    if manifest.get("bindings") != dict(binding_resolver(Path(output), n8_output)) or manifest.get("code_sha256") != code_hashes():
        raise RuntimeError(f"{surface} binding or code closure changed")
    return {"seal": seal, "manifest": manifest}


def verify_all(output: Path, n8_output: Path, *, binding_resolver=canonical_bindings) -> dict:
    verified = {surface: verify_surface(output, n8_output, surface, binding_resolver=binding_resolver) for surface in SURFACES}
    if len({row["seal"]["recipient"] for row in verified.values()}) != 2:
        raise RuntimeError("N9 protected recipients are not distinct")
    development = verified["development"]["manifest"]
    confirmation = verified["confirmation"]["manifest"]
    if development["cross_identity_commitments_sha256"] != confirmation["identity_commitments_sha256"] or confirmation["cross_identity_commitments_sha256"] != development["identity_commitments_sha256"]:
        raise RuntimeError("N9 protected cross commitments are not reciprocal")
    return verified


def burn_surface(
    output: Path, n8_output: Path, surface: str, *, identity: Path, crypto=None,
    binding_resolver=canonical_bindings,
) -> str:
    if surface not in SURFACES:
        raise ValueError("surface must be development or confirmation")
    if surface == "confirmation":
        result_path = Path(output) / "development-result.json"
        if not result_path.is_file() or not json.loads(result_path.read_text(encoding="utf-8")).get("admission", {}).get("passed"):
            raise RuntimeError("N9 confirmation requires a passing development result")
    verified = verify_surface(output, n8_output, surface, binding_resolver=binding_resolver)
    seal = verified["seal"]
    if seal["state"] != "sealed-unspent":
        raise RuntimeError(f"{surface} surface is already spent")
    crypto = crypto or AgeCrypto()
    if crypto.recipient_for_identity(identity) != seal["recipient"]:
        raise RuntimeError(f"identity does not match {surface} recipient")
    lock = Path(output) / _names(surface)["burn_lock"]
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(f"{surface} burn is already claimed") from error
    try:
        os.write(descriptor, b"permanent-burn-claim\n")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    capability = secrets.token_hex(32)
    atomic_write_json(
        Path(output) / _names(surface)["seal"],
        {**seal, "state": "spent", "capability_sha256": hashlib.sha256(capability.encode()).hexdigest()},
        forbid_spent_reopen=True,
    )
    return capability


def open_surface(
    output: Path, n8_output: Path, surface: str, *, identity: Path, capability: str, crypto=None,
    binding_resolver=canonical_bindings,
) -> dict[str, np.ndarray]:
    output = Path(output)
    names = _names(surface)
    seal = verify_surface(output, n8_output, surface, binding_resolver=binding_resolver)["seal"]
    capability_hash = hashlib.sha256(capability.encode()).hexdigest()
    if seal["state"] != "spent" or capability_hash != seal.get("capability_sha256"):
        raise RuntimeError("invalid spent capability")
    if seal.get("access_claimed") or (output / names["lock"]).exists() or (output / names["access"]).exists():
        raise RuntimeError(f"{surface} plaintext access was already claimed")
    descriptor = os.open(output / names["lock"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    atomic_write_json(
        output / names["access"],
        {"schema": "frothseg.constraint-distill-access/v1", "surface": surface,
         "state": "claimed", "archive_sha256": seal["archive_sha256"],
         "capability_sha256": capability_hash},
    )
    atomic_write_json(
        output / names["seal"],
        {**seal, "access_claimed": True, "access_receipt_sha256": _sha256(output / names["access"])},
        forbid_spent_reopen=True,
    )
    crypto = crypto or AgeCrypto()
    if crypto.recipient_for_identity(identity) != seal["recipient"]:
        raise RuntimeError(f"{surface} identity mismatch")
    plaintext = crypto.decrypt((output / names["archive"]).read_bytes(), identity=identity)
    with np.load(io.BytesIO(plaintext), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    plaintext = b""
    rows = json.loads(str(arrays["private_plan_json"].item()))
    cross = json.loads(str(arrays["cross_commitments_json"].item()))
    manifest = verify_surface(output, n8_output, surface, binding_resolver=binding_resolver)["manifest"]
    if (
        _digest(rows) != manifest["row_contract_sha256"]
        or _digest([row["spec"] for row in rows]) != manifest["generator_contract_sha256"]
        or _digest(_commitments(rows)) != manifest["identity_commitments_sha256"]
        or _digest(cross) != manifest["cross_identity_commitments_sha256"]
    ):
        raise RuntimeError(f"{surface} plaintext differs from sealed commitments")
    own = _sets(rows)
    for key in KEYS:
        hashes = {hashlib.sha256(f"frothseg-n9/{key}/{value}".encode()).hexdigest() for value in own[key]}
        if hashes.intersection(set(cross.get(key, []))):
            raise RuntimeError(f"{surface} overlaps the other protected surface")
    if arrays["images"].shape != (SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError(f"{surface} plaintext array contract mismatch")
    return {name: arrays[name] for name in ("images", "labels", "sample_ids", "group_ids", "conditions", "appearance_indices")}

