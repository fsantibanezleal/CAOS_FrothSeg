"""Dual-surface custody, identity binding, and evidence ledger for N7."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import secrets
import sys
import platform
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
from research.frontier.affinity_graph.protocol import confirmation_plan as n5_confirmation_plan  # noqa: E402
from research.frontier.instance_vector.protocol import confirmation_plan as n4_confirmation_plan  # noqa: E402
from research.frontier.lamella_refine.protocol import (  # noqa: E402
    AgeCrypto,
    TestCrypto,
    atomic_write_json,
    canonical_comparator_bindings,
    confirmation_plan as n3_confirmation_plan,
)

N5_IDENTITY_SHA256 = "4220ff4e0ab02a5acfd781042c5dbdbb79f7a36f4bec2d3a326edebead6e7996"
CONDITIONS = 16
GROUPS_PER_CONDITION = 8
APPEARANCES_PER_GROUP = 2
GROUP_COUNT = 128
SAMPLE_COUNT = 256
IMAGE_SIZE = 192
KEYS = ("sample_id", "group_id", "geometry_seed", "appearance_seed")
SURFACES = {
    "development": {
        "generation": 7,
        "source_id": "frothseg-synthetic-v7-development",
        "recipient_env": "CAOS_DEVELOPMENT_AGE_RECIPIENT",
    },
    "confirmation": {
        "generation": 8,
        "source_id": "frothseg-synthetic-v8-confirmation",
        "recipient_env": "CAOS_CONFIRMATION_AGE_RECIPIENT",
    },
}
CALIBRATION_NAME = "calibration-result.json"
CALIBRATION_SEAL = "calibration-result.seal.json"
DEVELOPMENT_RESULT = "development-result.json"
DEVELOPMENT_SEAL = "development-result.seal.json"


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
            training, temporary = Path(self.training_root).resolve(), Path(self.temp_root).resolve()
            if (
                training.drive.casefold() != "e:"
                or temporary.drive.casefold() != "e:"
                or training.name != "FrothSeg"
                or training.parent.name != "_Training"
                or temporary.name != "FrothSeg"
                or temporary.parent.name != "_Temp"
            ):
                raise RuntimeError("N7 roots must resolve under the designated E-drive roots")
            expected = (training / "n7-morph-affinity").resolve()
        if output != expected:
            raise RuntimeError(f"N7 output must resolve exactly to {expected}")
        return output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def _names(surface: str) -> dict[str, str]:
    generation = SURFACES[surface]["generation"]
    prefix = f"{surface}-g{generation}"
    return {
        "archive": f"{prefix}.npz.age",
        "manifest": f"{prefix}.manifest.json",
        "seal": f"{prefix}.seal.json",
        "access": f"{prefix}.access.json",
        "lock": f"{prefix}.access.lock",
        "burn_lock": f"{prefix}.burn.lock",
    }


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


def create_surface_plan(surface: str, *, randbits: Callable[[int], int] = secrets.randbits) -> list[dict]:
    """Create a fresh high-entropy plan; callers must never persist it outside ciphertext."""

    if surface not in SURFACES:
        raise ValueError("surface must be development or confirmation")
    contract = SURFACES[surface]
    rows = []
    used_seeds: set[int] = set()
    used_groups: set[str] = set()
    for condition in _condition_specs():
        for _group_index in range(GROUPS_PER_CONDITION):
            geometry_seed = randbits(63)
            group_entropy = randbits(128)
            while geometry_seed in used_seeds or geometry_seed + 2 >= 2**63:
                geometry_seed = randbits(63)
            group_id = f"syn{contract['generation']}-{condition.name}-{group_entropy:032x}"
            while group_id in used_groups:
                group_entropy = randbits(128)
                group_id = f"syn{contract['generation']}-{condition.name}-{group_entropy:032x}"
            used_seeds.add(geometry_seed)
            used_groups.add(group_id)
            rows.extend(
                _row(sample)
                for sample in _group_samples(
                    condition=condition,
                    group_id=group_id,
                    geometry_seed=geometry_seed,
                    split=surface,
                    latent_index=len(used_groups) - 1,
                    image_size=IMAGE_SIZE,
                    appearance_variants=APPEARANCES_PER_GROUP,
                    source_id=contract["source_id"],
                )
            )
    return rows


def _sets(rows: Sequence[dict]) -> dict[str, set]:
    return {key: {row[key] for row in rows} for key in KEYS}


def protected_key_sets() -> dict[str, dict[str, set]]:
    return {
        "working": _sets([_row(sample) for sample in learned_dataset_matrix()]),
        "generation1": _sets([_row(sample) for sample in reserve_dataset_matrix()]),
        "generation2": _sets([_row(sample) for sample in reserve_g2_matrix()]),
        "generation3": _sets(n3_confirmation_plan()),
        "generation4": _sets(n4_confirmation_plan()),
        "generation5": _sets(n5_confirmation_plan()),
    }


def _identity_commitments(rows: Sequence[dict]) -> dict[str, list[str]]:
    return {
        key: sorted(
            hashlib.sha256(f"frothseg-n7/{key}/{value}".encode()).hexdigest()
            for value in _sets(rows)[key]
        )
        for key in KEYS
    }


def _validate_one_plan(surface: str, rows: Sequence[dict]) -> dict:
    if surface not in SURFACES or len(rows) != SAMPLE_COUNT:
        raise ValueError("surface plan has the wrong identity or sample count")
    candidate = _sets(rows)
    if any(
        len(candidate[key])
        != (GROUP_COUNT if key in {"group_id", "geometry_seed"} else SAMPLE_COUNT)
        for key in KEYS
    ):
        raise ValueError(f"{surface} identity cardinality is invalid")
    expected_source = SURFACES[surface]["source_id"]
    if any(
        row.get("split") != surface
        or row.get("source_id") != expected_source
        or row.get("spec", {}).get("seed") != row.get("geometry_seed")
        or row.get("spec", {}).get("appearance_seed") != row.get("appearance_seed")
        for row in rows
    ):
        raise ValueError(f"{surface} generator contract is invalid")
    conditions = {row["condition_id"] for row in rows}
    if conditions != {condition.name for condition in _condition_specs()}:
        raise ValueError(f"{surface} condition matrix is incomplete")
    protected = protected_key_sets()
    proof = {"protected": {}, "candidate_commitments_sha256": _digest(_identity_commitments(rows))}
    for name, identities in protected.items():
        proof["protected"][name] = {}
        for key in KEYS:
            overlap = sorted(candidate[key] & identities[key])
            proof["protected"][name][key] = overlap[:10]
            if overlap:
                raise ValueError(f"{surface} overlaps {name} on {key}")
    return proof


def validate_surface_plans(plans: Mapping[str, Sequence[dict]]) -> dict:
    if set(plans) != set(SURFACES):
        raise ValueError("both generation-7 and generation-8 plans are required")
    proofs = {}
    for surface in SURFACES:
        rows = list(plans[surface])
        proofs[surface] = _validate_one_plan(surface, rows)
    first, second = (_sets(list(plans[name])) for name in ("development", "confirmation"))
    cross = {}
    for key in KEYS:
        overlap = sorted(first[key] & second[key])
        cross[key] = overlap[:10]
        if overlap:
            raise ValueError(f"generation 7 overlaps generation 8 on {key}")
    return {"passed": True, "generation6": "absent", "surfaces": proofs, "cross_surface": cross}


def _materialize(rows: Sequence[dict], image_size: int) -> tuple[np.ndarray, np.ndarray]:
    images = np.empty((len(rows), image_size, image_size), np.uint8)
    labels = np.empty((len(rows), image_size, image_size), np.uint16)
    for index, row in enumerate(rows):
        scene = generate(FrothSpec(**row["spec"]))
        images[index] = np.round(scene["image"] * 255).astype(np.uint8)
        labels[index] = scene["labels"].astype(np.uint16)
    return images, labels


def _archive(
    rows: Sequence[dict],
    images: np.ndarray,
    labels: np.ndarray,
    *,
    cross_identity_commitments: Mapping[str, Sequence[str]],
) -> bytes:
    expected = (SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE)
    if images.shape != expected or labels.shape != expected or images.dtype != np.uint8 or labels.dtype != np.uint16:
        raise ValueError("surface materializer violates the frozen array contract")
    stream = io.BytesIO()
    np.savez_compressed(
        stream,
        images=images,
        labels=labels,
        sample_ids=np.asarray([row["sample_id"] for row in rows]),
        group_ids=np.asarray([row["group_id"] for row in rows]),
        conditions=np.asarray([row["condition_id"] for row in rows]),
        appearance_indices=np.asarray([row["appearance_index"] for row in rows], np.int16),
        private_plan_json=np.asarray(json.dumps(rows, sort_keys=True, separators=(",", ":"))),
        cross_identity_commitments_json=np.asarray(
            json.dumps(cross_identity_commitments, sort_keys=True, separators=(",", ":"))
        ),
    )
    return stream.getvalue()


def code_hashes() -> dict[str, str]:
    folder = Path(__file__).parent
    return {
        path.name: _sha256(path)
        for path in sorted(folder.glob("*.py"))
        if not path.name.startswith("test_")
    } | {"PREREGISTRATION.md": _sha256(folder / "PREREGISTRATION.md")}


def execution_closure_hashes() -> dict[str, str]:
    """Bind every repository source executed by generation, inference, decoding, and scoring."""

    roots = (
        ROOT / "research/frontier/affinity_graph",
        ROOT / "research/frontier/lamella_refine",
        ROOT / "data-pipeline/fslab",
    )
    paths = sorted(
        path
        for folder in roots
        for path in folder.rglob("*.py")
        if not path.name.startswith("test_") and "__pycache__" not in path.parts
    )
    if not paths:
        raise RuntimeError("executed source closure is empty")
    return {path.relative_to(ROOT).as_posix(): _sha256(path) for path in paths}


def runtime_environment_identity() -> dict:
    """Freeze package and CUDA-visible identity without accepting caller declarations."""

    packages = {}
    for name in ("numpy", "scipy", "scikit-image", "torch", "torchvision", "cellpose"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        import torch

        cuda = {
            "torch_cuda": torch.version.cuda,
            "available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()),
            "devices": [
                {
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                }
                for index in range(torch.cuda.device_count())
            ],
        }
    except Exception as error:
        cuda = {"error": f"{type(error).__name__}: {error}"}
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
        "cuda_visible": cuda,
    }


def canonical_n5_binding(n5_output: Path) -> dict:
    n5_output = Path(n5_output).resolve()
    identity_path = n5_output / "candidate-identity.json"
    report_path = n5_output / "training-run.json"
    seal_path = n5_output / "training-run.seal.json"
    for path in (identity_path, report_path, seal_path):
        if not path.is_file():
            raise RuntimeError("complete frozen N5 identity is required")
    if _sha256(identity_path) != N5_IDENTITY_SHA256:
        raise RuntimeError("N5 candidate identity hash differs from the preregistration")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if (
        identity.get("method") != "affinity_graph"
        or report.get("state") != "trained"
        or report.get("candidate_identity_sha256") != N5_IDENTITY_SHA256
        or seal.get("report_sha256") != _sha256(report_path)
        or seal.get("identity_sha256") != N5_IDENTITY_SHA256
    ):
        raise RuntimeError("N5 identity metadata is inconsistent")
    checkpoints = identity.get("bindings") or []
    if len(checkpoints) != 3:
        raise RuntimeError("N5 requires exactly three selected checkpoints")
    for binding in checkpoints:
        path = Path(binding.get("path", "")).resolve()
        if not path.is_file() or n5_output not in path.parents:
            raise RuntimeError("N5 checkpoint is missing or redirected")
        if _sha256(path) != binding.get("sha256") or path.stat().st_size != binding.get("bytes"):
            raise RuntimeError("N5 checkpoint hash or size mismatch")
    decoder = ROOT / "research/frontier/affinity_graph/model.py"
    inference = ROOT / "research/frontier/affinity_graph/evaluator.py"
    return {
        "candidate_identity": {"path": str(identity_path), "sha256": N5_IDENTITY_SHA256},
        "checkpoints": checkpoints,
        "decoder": {"path": str(decoder), "sha256": _sha256(decoder)},
        "inference": {"path": str(inference), "sha256": _sha256(inference)},
    }


def canonical_bindings(n5_output: Path) -> dict:
    return {
        "n5": canonical_n5_binding(n5_output),
        "comparators": canonical_comparator_bindings(),
        "execution_closure_sha256": execution_closure_hashes(),
        "runtime_environment": runtime_environment_identity(),
    }


def _create_and_seal_surfaces(
    output: Path,
    *,
    policy: StoragePolicy,
    cryptos: Mapping[str, object],
    materializer: Callable,
    binding_resolver: Callable[[Path], Mapping],
) -> dict:
    output = policy.validate_output(output)
    output.mkdir(parents=True, exist_ok=True)
    names = {surface: _names(surface) for surface in SURFACES}
    if all((output / names[surface]["seal"]).is_file() for surface in SURFACES):
        return verify_all_surfaces(output, binding_resolver=binding_resolver)
    if any(
        (output / name).exists()
        for values in names.values()
        for key, name in values.items()
        if key != "burn_lock"
    ):
        raise RuntimeError("partial N7 dual-surface state already exists")
    plans = {surface: create_surface_plan(surface) for surface in SURFACES}
    overlap = validate_surface_plans(plans)
    bindings = dict(binding_resolver(output.parent / "n5-affinity-graph"))
    closure = code_hashes()
    recipients = {}
    for surface in SURFACES:
        crypto = cryptos[surface]
        if not policy.test_only and isinstance(crypto, TestCrypto):
            raise RuntimeError("fixture crypto is forbidden in production")
        recipients[surface] = (
            getattr(crypto, "recipient", None)
            if policy.test_only
            else os.environ.get(SURFACES[surface]["recipient_env"])
        )
        if not recipients[surface]:
            raise RuntimeError(f"{SURFACES[surface]['recipient_env']} is required")
    if recipients["development"] == recipients["confirmation"]:
        raise RuntimeError("development and confirmation require distinct age recipients")
    manifests = {}
    for surface in SURFACES:
        rows = plans[surface]
        images, labels = materializer(rows, IMAGE_SIZE)
        other = "confirmation" if surface == "development" else "development"
        cross_commitments = _identity_commitments(plans[other])
        plaintext = _archive(
            rows,
            images,
            labels,
            cross_identity_commitments=cross_commitments,
        )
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
            "schema": "frothseg.morph-affinity-surface-manifest/v1",
            "surface": surface,
            "generation": SURFACES[surface]["generation"],
            "source_id": SURFACES[surface]["source_id"],
            "sample_count": SAMPLE_COUNT,
            "group_count": GROUP_COUNT,
            "image_size": IMAGE_SIZE,
            "generation6": "absent",
            "archive": {"path": names[surface]["archive"], "bytes": archive_path.stat().st_size, "sha256": _sha256(archive_path)},
            "row_contract_sha256": _digest(rows),
            "generator_contract_sha256": _digest([row["spec"] for row in rows]),
            "identity_commitments_sha256": _digest(_identity_commitments(rows)),
            "cross_identity_commitments_sha256": _digest(cross_commitments),
            "overlap_proof": {
                "passed": True,
                "prior_surface_count": 6,
                "cross_surface_zero": True,
                "proof_sha256": _digest(overlap),
            },
            "bindings": bindings,
            "code_sha256": closure,
            "encryption": {"format": "age", "recipient": recipients[surface], "plaintext_persisted": False},
        }
        atomic_write_json(output / names[surface]["manifest"], manifest)
        atomic_write_json(
            output / names[surface]["seal"],
            {
                "schema": "frothseg.morph-affinity-surface-seal/v1",
                "surface": surface,
                "state": "sealed-unspent",
                "archive_sha256": manifest["archive"]["sha256"],
                "manifest_sha256": _sha256(output / names[surface]["manifest"]),
                "recipient": recipients[surface],
                "capability_sha256": None,
                "access_claimed": False,
            },
        )
        manifests[surface] = manifest
    return {"manifests": manifests, "overlap_proof": overlap}


def create_and_seal_surfaces(output: Path) -> dict:
    return _create_and_seal_surfaces(
        output,
        policy=StoragePolicy.production(),
        cryptos={name: AgeCrypto() for name in SURFACES},
        materializer=_materialize,
        binding_resolver=canonical_bindings,
    )


def _test_create_and_seal_surfaces(output: Path, **kwargs) -> dict:
    policy = kwargs.get("policy")
    if "PYTEST_CURRENT_TEST" not in os.environ or not policy or not policy.test_only:
        raise RuntimeError("fixture surface builder is pytest-only")
    return _create_and_seal_surfaces(output, **kwargs)


def verify_surface(
    output: Path,
    surface: str,
    *,
    binding_resolver: Callable[[Path], Mapping] = canonical_bindings,
) -> dict:
    output, names = Path(output), _names(surface)
    seal_path, manifest_path, archive_path = (output / names[key] for key in ("seal", "manifest", "archive"))
    if not seal_path.is_file():
        raise RuntimeError(f"{surface} seal is missing")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("state") not in {"sealed-unspent", "spent"}:
        raise RuntimeError(f"{surface} state is invalid")
    if not manifest_path.is_file() or _sha256(manifest_path) != seal.get("manifest_sha256"):
        raise RuntimeError(f"{surface} manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not archive_path.is_file() or _sha256(archive_path) != seal.get("archive_sha256"):
        raise RuntimeError(f"{surface} archive digest mismatch")
    forbidden = {"rows", "geometry_seed_base", "spec", "geometry_seed", "appearance_seed"}
    if forbidden.intersection(manifest):
        raise RuntimeError(f"{surface} manifest discloses protected plan material")
    if manifest.get("bindings") != dict(binding_resolver(output.parent / "n5-affinity-graph")):
        raise RuntimeError(f"{surface} artifact binding mismatch")
    if manifest.get("code_sha256") != code_hashes():
        raise RuntimeError(f"{surface} code closure changed after sealing")
    return {"seal": seal, "manifest": manifest}


def verify_all_surfaces(output: Path, *, binding_resolver=canonical_bindings) -> dict:
    verified = {
        name: verify_surface(output, name, binding_resolver=binding_resolver) for name in SURFACES
    }
    recipients = {value["seal"]["recipient"] for value in verified.values()}
    if len(recipients) != 2:
        raise RuntimeError("sealed surfaces do not have distinct recipients")
    development = verified["development"]["manifest"]
    confirmation = verified["confirmation"]["manifest"]
    if (
        development.get("cross_identity_commitments_sha256")
        != confirmation.get("identity_commitments_sha256")
        or confirmation.get("cross_identity_commitments_sha256")
        != development.get("identity_commitments_sha256")
    ):
        raise RuntimeError("surface cross commitments are not reciprocal")
    return verified


def record_calibration(output: Path, report: Mapping, *, binding_resolver=canonical_bindings) -> dict:
    output = Path(output)
    verify_all_surfaces(output, binding_resolver=binding_resolver)
    if (output / CALIBRATION_SEAL).exists() or (output / CALIBRATION_NAME).exists():
        raise RuntimeError("the one N7 calibration outcome is already frozen")
    from research.frontier.lamella_refine.admission import aggregate_rows, failure_row

    from .selector import _calibration_clauses, calibration_grid

    document = dict(report)
    grid = document.get("grid")
    comparators = document.get("comparators") or {}
    comparator_rows = document.get("comparator_rows") or {}
    expected_configs = [config.as_dict() for config in calibration_grid()]
    if (
        document.get("schema") != "frothseg.morph-affinity-calibration/v1"
        or document.get("grid_size") != len(expected_configs)
        or not isinstance(grid, list)
        or len(grid) != len(expected_configs)
        or [row.get("configuration") for row in grid] != expected_configs
        or set(comparators) != {"n1", "cellpose_sam"}
        or set(comparator_rows) != {"n1", "cellpose_sam"}
    ):
        raise RuntimeError("calibration report does not contain the exact frozen grid")
    for name in ("n1", "cellpose_sam"):
        if len(comparator_rows[name]) != 64:
            raise RuntimeError("calibration comparator rows are incomplete")
        summary = aggregate_rows(comparator_rows[name], split="calibration")
        summary.pop("rows")
        if summary != comparators[name]:
            raise RuntimeError("calibration comparator summary differs from scored rows")
    eligible = []
    for row in grid:
        candidate_rows = row.get("candidate_rows") or []
        if len(candidate_rows) != 64:
            raise RuntimeError("calibration grid does not retain all 64 scored rows")
        for scored in candidate_rows:
            if scored.get("failed"):
                expected = failure_row(
                    sample_id=str(scored["sample_id"]),
                    group_id=str(scored["group_id"]),
                    condition_id=str(scored["condition_id"]),
                    appearance_index=int(scored["appearance_index"]),
                    n_gt=int(scored["nGt"]),
                    failure_class=str(scored["failure_class"]),
                    message=str(scored["failure_message"]),
                )
                if scored != expected:
                    raise RuntimeError("calibration failure row differs from the shared contract")
        recomputed_summary = aggregate_rows(candidate_rows, split="calibration")
        summary = row.get("candidate_summary") or {}
        expected_summary = {
            key: value for key, value in recomputed_summary.items() if key != "rows"
        }
        if summary != expected_summary or row.get("mean_ap") != recomputed_summary["mean_ap"]:
            raise RuntimeError("calibration summary differs from retained scored rows")
        clauses = _calibration_clauses(summary, comparators["n1"], comparators["cellpose_sam"])
        if row.get("clauses") != clauses or len(row.get("selector_decisions") or []) != 64:
            raise RuntimeError("calibration grid evidence is incomplete or inconsistent")
        if all(clauses.values()):
            eligible.append(row)
    winner = max(eligible, key=lambda row: row["mean_ap"]) if eligible else None
    selected = document.get("selected")
    selected_row = None if selected is None else {
        key: value for key, value in selected.items() if key != "calibration_median_d32"
    }
    if document.get("passed") != bool(eligible) or selected_row != winner:
        raise RuntimeError("calibration pass/null or winner differs from the frozen rule")
    working = document.get("working_surface") or {}
    sample_ids = working.get("sample_ids") or []
    if (
        len(sample_ids) != 64
        or len(set(sample_ids)) != 64
        or working.get("split") != "calibration"
        or not working.get("cache_archive_sha256")
        or not working.get("working_contract_sha256")
    ):
        raise RuntimeError("calibration is not bound to the 64-case working surface")
    if binding_resolver is canonical_bindings:
        from research.frontier.affinity_graph.working_data import verify_working_cache

        cache_manifest, cache = verify_working_cache(output.parent / "n5-affinity-graph")
        indices = np.flatnonzero(cache["splits"] == "calibration")
        expected_ids = [str(value) for value in cache["sample_ids"][indices]]
        if (
            sample_ids != expected_ids
            or working["cache_archive_sha256"] != cache_manifest["archive"]["sha256"]
            or working["working_contract_sha256"]
            != cache_manifest["working_contract_sha256"]
        ):
            raise RuntimeError("calibration working surface differs from the canonical cache")
    identities = {}
    for surface in SURFACES:
        names = _names(surface)
        verified = verify_surface(output, surface, binding_resolver=binding_resolver)
        if verified["seal"]["state"] != "sealed-unspent":
            raise RuntimeError("calibration must freeze two still-unspent surfaces")
        identities[surface] = {
            "archive_sha256": _sha256(output / names["archive"]),
            "manifest_sha256": _sha256(output / names["manifest"]),
            "seal_sha256": _sha256(output / names["seal"]),
            "recipient": verified["seal"]["recipient"],
        }
    payload = {
        **document,
        "code_sha256": code_hashes(),
        "execution_closure_sha256": execution_closure_hashes(),
        "sealed_surface_identities": identities,
    }
    atomic_write_json(output / CALIBRATION_NAME, payload)
    atomic_write_json(output / CALIBRATION_SEAL, {"report_sha256": _sha256(output / CALIBRATION_NAME)})
    return payload


def read_calibration_outcome(output: Path) -> dict:
    output = Path(output)
    if not (output / CALIBRATION_NAME).is_file() or not (output / CALIBRATION_SEAL).is_file():
        raise RuntimeError("frozen N7 calibration outcome is required")
    report = json.loads((output / CALIBRATION_NAME).read_text(encoding="utf-8"))
    seal = json.loads((output / CALIBRATION_SEAL).read_text(encoding="utf-8"))
    if (
        seal.get("report_sha256") != _sha256(output / CALIBRATION_NAME)
        or report.get("code_sha256") != code_hashes()
        or report.get("execution_closure_sha256") != execution_closure_hashes()
    ):
        raise RuntimeError("N7 calibration evidence is stale or tampered")
    identities = report.get("sealed_surface_identities") or {}
    if set(identities) != set(SURFACES):
        raise RuntimeError("N7 calibration does not bind both sealed surfaces")
    for surface, expected in identities.items():
        names = _names(surface)
        if (
            _sha256(output / names["archive"]) != expected.get("archive_sha256")
            or _sha256(output / names["manifest"]) != expected.get("manifest_sha256")
        ):
            raise RuntimeError(f"{surface} identity changed after calibration")
        current = json.loads((output / names["seal"]).read_text(encoding="utf-8"))
        if current.get("recipient") != expected.get("recipient"):
            raise RuntimeError(f"{surface} recipient changed after calibration")
        if current.get("state") == "sealed-unspent" and _sha256(output / names["seal"]) != expected.get("seal_sha256"):
            raise RuntimeError(f"{surface} unspent seal changed after calibration")
    return report


def verify_calibration(output: Path, *, require_unspent_surface: str | None = None) -> dict:
    output = Path(output)
    report = read_calibration_outcome(output)
    if not report.get("passed") or not report.get("selected"):
        raise RuntimeError("the frozen N7 calibration outcome is null")
    if require_unspent_surface is not None:
        if require_unspent_surface not in SURFACES:
            raise ValueError("unknown required surface")
        names = _names(require_unspent_surface)
        current = json.loads((output / names["seal"]).read_text(encoding="utf-8"))
        expected = report["sealed_surface_identities"][require_unspent_surface]
        if current.get("state") != "sealed-unspent" or _sha256(output / names["seal"]) != expected["seal_sha256"]:
            raise RuntimeError(f"{require_unspent_surface} no longer matches its calibrated unspent seal")
    return report


def record_development(output: Path, report: Mapping) -> dict:
    output = Path(output)
    if (output / DEVELOPMENT_SEAL).exists() or (output / DEVELOPMENT_RESULT).exists():
        raise RuntimeError("development evidence is already frozen")
    verified = verify_surface(output, "development")
    names = _names("development")
    seal = verified["seal"]
    access_path = output / names["access"]
    if (
        seal.get("state") != "spent"
        or not seal.get("access_claimed")
        or not access_path.is_file()
        or seal.get("access_receipt_sha256") != _sha256(access_path)
    ):
        raise RuntimeError("development result requires authenticated spent access")
    access = json.loads(access_path.read_text(encoding="utf-8"))
    if (
        access.get("state") != "claimed"
        or access.get("surface") != "development"
        or access.get("archive_sha256") != seal.get("archive_sha256")
    ):
        raise RuntimeError("development access receipt is invalid")
    document = dict(report)
    if document.get("schema") != "frothseg.morph-affinity-development-result/v1":
        raise RuntimeError("development result schema is invalid")
    no_verdict = document.get("admission") == {
        "passed": False,
        "verdict": "infrastructure-no-verdict",
    }
    if not no_verdict:
        from .admission import admission

        arms = document.get("arms")
        if not isinstance(arms, Mapping):
            raise RuntimeError("development result arms are missing")
        recomputed = admission(arms, split="fresh-development")
        if document.get("admission") != recomputed:
            raise RuntimeError("development admission does not match recomputation")
        if document.get("access_sha256") != _sha256(access_path):
            raise RuntimeError("development result is not bound to its access receipt")
    payload = {
        **document,
        "code_sha256": code_hashes(),
        "surface_identity": {
            "archive_sha256": seal["archive_sha256"],
            "manifest_sha256": seal["manifest_sha256"],
            "access_sha256": _sha256(access_path),
        },
    }
    atomic_write_json(output / DEVELOPMENT_RESULT, payload)
    atomic_write_json(output / DEVELOPMENT_SEAL, {"report_sha256": _sha256(output / DEVELOPMENT_RESULT)})
    return payload


def verify_development_pass(output: Path) -> dict:
    output = Path(output)
    if not (output / DEVELOPMENT_RESULT).is_file() or not (output / DEVELOPMENT_SEAL).is_file():
        raise RuntimeError("development evidence is missing")
    report = json.loads((output / DEVELOPMENT_RESULT).read_text(encoding="utf-8"))
    seal = json.loads((output / DEVELOPMENT_SEAL).read_text(encoding="utf-8"))
    if (
        seal.get("report_sha256") != _sha256(output / DEVELOPMENT_RESULT)
        or not report.get("admission", {}).get("passed")
        or report.get("code_sha256") != code_hashes()
    ):
        raise RuntimeError("passed development evidence is stale, failed, or tampered")
    verified = verify_surface(output, "development")
    names = _names("development")
    access_path = output / names["access"]
    surface_identity = report.get("surface_identity") or {}
    if (
        not verified["seal"].get("access_claimed")
        or not access_path.is_file()
        or surface_identity.get("archive_sha256") != verified["seal"].get("archive_sha256")
        or surface_identity.get("manifest_sha256") != verified["seal"].get("manifest_sha256")
        or surface_identity.get("access_sha256") != _sha256(access_path)
    ):
        raise RuntimeError("development evidence is not bound to authenticated surface access")
    from .admission import admission

    if report.get("admission") != admission(report.get("arms", {}), split="fresh-development"):
        raise RuntimeError("development admission recomputation failed")
    return report


def _burn_surface(
    output: Path,
    surface: str,
    *,
    identity: Path,
    crypto=None,
    binding_resolver=canonical_bindings,
    crash_at: str | None = None,
) -> str:
    output = Path(output)
    verify_calibration(output, require_unspent_surface=surface)
    if surface == "confirmation":
        verify_development_pass(output)
    elif surface != "development":
        raise ValueError("surface must be development or confirmation")
    verified = verify_surface(output, surface, binding_resolver=binding_resolver)
    seal = verified["seal"]
    if seal["state"] != "sealed-unspent":
        raise RuntimeError(f"{surface} surface is already spent")
    crypto = crypto or AgeCrypto()
    if crypto.recipient_for_identity(identity) != seal["recipient"]:
        raise RuntimeError(f"identity does not match {surface} recipient")
    burn_lock = output / _names(surface)["burn_lock"]
    try:
        descriptor = os.open(burn_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(f"{surface} burn is already claimed") from error
    try:
        os.write(descriptor, b"permanent-burn-claim\n")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if crash_at == "after_claim":
        raise RuntimeError("injected-after-burn-claim")
    capability = secrets.token_hex(32)
    atomic_write_json(
        output / _names(surface)["seal"],
        {**seal, "state": "spent", "capability_sha256": hashlib.sha256(capability.encode()).hexdigest()},
        forbid_spent_reopen=True,
    )
    return capability


def burn_surface(
    output: Path,
    surface: str,
    *,
    identity: Path,
    crypto=None,
    binding_resolver=canonical_bindings,
) -> str:
    return _burn_surface(
        output,
        surface,
        identity=identity,
        crypto=crypto,
        binding_resolver=binding_resolver,
    )


def _test_burn_surface(output: Path, surface: str, *, crash_at: str, **kwargs) -> str:
    if "PYTEST_CURRENT_TEST" not in os.environ:
        raise RuntimeError("fixture burn hook is pytest-only")
    return _burn_surface(output, surface, crash_at=crash_at, **kwargs)


def open_surface(
    output: Path,
    surface: str,
    *,
    identity: Path,
    capability: str,
    crypto=None,
    binding_resolver=canonical_bindings,
) -> dict[str, np.ndarray]:
    """Permanently claim a surface before identity validation and decryption."""

    output, names = Path(output), _names(surface)
    seal = verify_surface(output, surface, binding_resolver=binding_resolver)["seal"]
    capability_sha256 = hashlib.sha256(capability.encode()).hexdigest()
    if seal["state"] != "spent" or capability_sha256 != seal.get("capability_sha256"):
        raise RuntimeError("invalid spent capability")
    if seal.get("access_claimed") or (output / names["lock"]).exists() or (output / names["access"]).exists():
        raise RuntimeError(f"{surface} plaintext access was already claimed")
    descriptor = os.open(output / names["lock"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descriptor, b"access-claim\n")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    atomic_write_json(
        output / names["access"],
        {"schema": "frothseg.morph-affinity-access/v1", "surface": surface, "state": "claimed", "archive_sha256": seal["archive_sha256"], "capability_sha256": capability_sha256},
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
    if arrays.get("images", np.empty(0)).shape != (SAMPLE_COUNT, IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError(f"{surface} plaintext array contract mismatch")
    try:
        rows = json.loads(str(arrays["private_plan_json"].item()))
        cross_commitments = json.loads(
            str(arrays["cross_identity_commitments_json"].item())
        )
    except Exception as error:
        raise RuntimeError(f"{surface} private plan is missing or invalid") from error
    manifest = verify_surface(
        output, surface, binding_resolver=binding_resolver
    )["manifest"]
    if (
        _digest(rows) != manifest.get("row_contract_sha256")
        or _digest([row["spec"] for row in rows])
        != manifest.get("generator_contract_sha256")
        or _digest(_identity_commitments(rows))
        != manifest.get("identity_commitments_sha256")
        or _digest(cross_commitments)
        != manifest.get("cross_identity_commitments_sha256")
    ):
        raise RuntimeError(f"{surface} decrypted plan differs from sealed commitments")
    _validate_one_plan(surface, rows)
    own_sets = _sets(rows)
    for key in KEYS:
        own_hashes = {
            hashlib.sha256(f"frothseg-n7/{key}/{value}".encode()).hexdigest()
            for value in own_sets[key]
        }
        if own_hashes.intersection(set(cross_commitments.get(key, []))):
            raise RuntimeError(f"{surface} decrypted plan overlaps the other surface on {key}")
    if (
        arrays["sample_ids"].tolist() != [row["sample_id"] for row in rows]
        or arrays["group_ids"].tolist() != [row["group_id"] for row in rows]
        or arrays["conditions"].tolist() != [row["condition_id"] for row in rows]
        or arrays["appearance_indices"].tolist()
        != [row["appearance_index"] for row in rows]
    ):
        raise RuntimeError(f"{surface} array identities differ from the private plan")
    return {
        name: arrays[name]
        for name in (
            "images",
            "labels",
            "sample_ids",
            "group_ids",
            "conditions",
            "appearance_indices",
        )
    }
