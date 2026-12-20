"""Fixed BS-3 field preparation, training, calibration, and recovery runner."""

from __future__ import annotations

import hashlib
import argparse
import io
import itertools
import json
import os
import platform
import random
import secrets
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from fslab.science.segment import mask_ap  # noqa: E402

from .experiment import cuda_smoke, preflight_cuda, verify_cuda_smoke  # noqa: E402
from .model import (  # noqa: E402
    CALIBRATION_GRID,
    SEEDS,
    CandidateConfig,
    apply_residuals,
    atomic_checkpoint_save,
    build_model,
    candidate_loss,
    load_recovery_checkpoint,
    training_targets,
)
from .oracle import _n1_probabilities, decode_oracle  # noqa: E402
from .protocol import StoragePolicy, atomic_write_json, require_sealed_before_cuda  # noqa: E402
from .working_data import SOURCE_CONTRACT_SHA256, verify_working_cache  # noqa: E402

FIELD_ARCHIVE = "frozen-n1-fields.npz"
FIELD_MANIFEST = "frozen-n1-fields.json"
FIELD_RECEIPT = "frozen-n1-fields.seal.json"
TRAINING_REPORT = "training-run.json"
TRAINING_RECEIPT = "training-run.seal.json"
SENTINEL_AP = 0.50
BASE_HASHES = (
    "996d4d911724d59287ceb084273559028276895973f9c4aa94682002eed7dba8",
    "d9b4ef87ac34da77bd9737e798602908b0724267901361d819318674cba2fafe",
    "2829f56c141ec86d98a905a6ff6ca92162e269dd4ba5719d70687bd505895c4e",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            descriptor = os.open(path.parent, os.O_RDONLY)
            os.fsync(descriptor)
            os.close(descriptor)
        except OSError:
            pass
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    _atomic_bytes(path, stream.getvalue())


def prepare_frozen_fields(output: Path) -> dict:
    """Compute N1 fields on working splits before CUDA and persist only under the training root."""

    policy = StoragePolicy.production()
    output = policy.validate_output(output)
    require_sealed_before_cuda(output)
    working_manifest, cache = verify_working_cache(output)
    archive_path, manifest_path = output / FIELD_ARCHIVE, output / FIELD_MANIFEST
    receipt_path = output / FIELD_RECEIPT
    if receipt_path.is_file():
        return load_frozen_fields(output)[0]
    if archive_path.exists() or manifest_path.exists():
        raise RuntimeError("partial unsealed frozen N1 field cache already exists")

    probabilities, base_hashes = _n1_probabilities(cache["images"])
    if tuple(base_hashes) != BASE_HASHES:
        raise RuntimeError("frozen N1 member hashes differ from the preregistered release")
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    base_logits = np.log(clipped / (1 - clipped)).astype(np.float32)
    _atomic_npz(
        archive_path,
        base_logits=base_logits,
        sample_ids=cache["sample_ids"],
        splits=cache["splits"],
        conditions=cache["conditions"],
        group_ids=cache["group_ids"],
    )
    manifest = {
        "schema": "frothseg.lamella-refine-frozen-fields/v1",
        "dataset_source_contract_sha256": SOURCE_CONTRACT_SHA256,
        "working_archive_sha256": working_manifest["archive"]["sha256"],
        "working_manifest_sha256": _sha256(output / "working-learned-v2-192.json"),
        "working_producer_sha256": working_manifest["producer_sha256"],
        "producer_sha256": {
            "training.py": _sha256(Path(__file__).resolve()),
            "oracle.py": _sha256(Path(__file__).with_name("oracle.py")),
        },
        "base_member_hashes": base_hashes,
        "sample_count": int(len(base_logits)),
        "split_counts": working_manifest["split_counts"],
        "shape": list(base_logits.shape),
        "dtype": str(base_logits.dtype),
        "archive": {
            "path": FIELD_ARCHIVE,
            "bytes": archive_path.stat().st_size,
            "sha256": _sha256(archive_path),
        },
    }
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(
        receipt_path,
        {
            "schema": "frothseg.lamella-refine-frozen-fields-seal/v1",
            "manifest_sha256": _sha256(manifest_path),
            "archive_sha256": manifest["archive"]["sha256"],
            "producer_sha256": manifest["producer_sha256"],
        },
    )
    return manifest


def load_frozen_fields(output: Path) -> tuple[dict, dict[str, np.ndarray]]:
    policy = StoragePolicy.production()
    output = policy.validate_output(output)
    manifest = json.loads((output / FIELD_MANIFEST).read_text(encoding="utf-8"))
    receipt = json.loads((output / FIELD_RECEIPT).read_text(encoding="utf-8"))
    archive_path = output / manifest["archive"]["path"]
    expected_producers = {
        "training.py": _sha256(Path(__file__).resolve()),
        "oracle.py": _sha256(Path(__file__).with_name("oracle.py")),
    }
    if (
        _sha256(archive_path) != manifest["archive"]["sha256"]
        or receipt.get("manifest_sha256") != _sha256(output / FIELD_MANIFEST)
        or receipt.get("archive_sha256") != manifest["archive"]["sha256"]
        or receipt.get("producer_sha256") != expected_producers
        or manifest.get("producer_sha256") != expected_producers
    ):
        raise RuntimeError("frozen N1 field archive checksum mismatch")
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    working_manifest, canonical = verify_working_cache(output)
    if (
        manifest.get("working_archive_sha256") != working_manifest["archive"]["sha256"]
        or not np.array_equal(arrays["sample_ids"], canonical["sample_ids"])
        or not np.array_equal(arrays["splits"], canonical["splits"])
        or not np.array_equal(arrays["conditions"], canonical["conditions"])
        or not np.array_equal(arrays["group_ids"], canonical["group_ids"])
    ):
        raise RuntimeError("frozen N1 fields differ from the canonical non-test working surface")
    if (
        arrays["base_logits"].shape != (320, 4, 192, 192)
        or arrays["base_logits"].dtype != np.float32
        or not np.isfinite(arrays["base_logits"]).all()
        or tuple(manifest.get("base_member_hashes", ())) != BASE_HASHES
    ):
        raise RuntimeError("frozen N1 field tensor contract mismatch")
    return manifest, arrays


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False


def _split_indices(cache: Mapping[str, np.ndarray], split: str) -> np.ndarray:
    indices = np.flatnonzero(cache["splits"] == split)
    if split == "train" and len(indices) != 192:
        raise RuntimeError("registered train split must contain 192 cases")
    if split in {"validation", "calibration"} and len(indices) != 64:
        raise RuntimeError(f"registered {split} split must contain 64 cases")
    return indices


def _best_epoch(history: Sequence[Mapping]) -> int:
    if not history:
        raise ValueError("cannot select a checkpoint from empty history")
    return int(min(history, key=lambda row: (float(row["validation_loss"]), int(row["epoch"])))["epoch"])


def _targets(labels: np.ndarray):
    import torch

    return torch.from_numpy(np.stack([training_targets(label) for label in labels]))


def _field_binding(output: Path, manifest: Mapping) -> dict:
    return {
        "archive_sha256": manifest["archive"]["sha256"],
        "manifest_sha256": _sha256(output / FIELD_MANIFEST),
        "receipt_sha256": _sha256(output / FIELD_RECEIPT),
        "working_archive_sha256": manifest["working_archive_sha256"],
        "working_manifest_sha256": manifest["working_manifest_sha256"],
        "working_producer_sha256": manifest["working_producer_sha256"],
        "producer_sha256": manifest["producer_sha256"],
    }


def train_member(output: Path, *, seed: int, resume: bool = True) -> dict:
    """Run one fixed 80-epoch member with epoch-level deterministic recovery."""

    import torch

    config = CandidateConfig(seed)
    policy = StoragePolicy.production()
    output = policy.validate_output(output)
    field_manifest, fields = load_frozen_fields(output)
    verify_cuda_smoke(output, field_binding=_field_binding(output, field_manifest))
    device = preflight_cuda(output)
    _seed_everything(seed)
    _, cache = verify_working_cache(output)
    train_indices = _split_indices(cache, "train")
    validation_indices = _split_indices(cache, "validation")
    images = torch.from_numpy(cache["images"].astype(np.float32)[:, None] / 255.0)
    base_logits = torch.from_numpy(fields["base_logits"])
    train_truth = _targets(cache["labels"][train_indices])
    validation_truth = _targets(cache["labels"][validation_indices])
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    member_dir = output / "members" / f"seed-{seed}"
    member_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = member_dir / "epoch-bundle.pt"
    history: list[dict] = []
    start_epoch = 0
    best_epoch = None
    best_model = None
    if resume and checkpoint_path.exists():
        checkpoint = load_recovery_checkpoint(
            checkpoint_path,
            config=config,
            dataset_sha256=SOURCE_CONTRACT_SHA256,
            base_hashes=field_manifest["base_member_hashes"],
            field_binding=_field_binding(output, field_manifest),
        )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
        history = list(checkpoint["history"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_epoch = int(checkpoint["best_epoch"])
        best_model = checkpoint["best_model"]

    completed_report_path = member_dir / "run.json"
    completed_weights_path = member_dir / "weights.npz"
    if start_epoch == config.epochs and completed_report_path.is_file() and completed_weights_path.is_file():
        completed = json.loads(completed_report_path.read_text(encoding="utf-8"))
        if (
            completed.get("config") != config.to_contract()
            or completed.get("history") != history
            or completed.get("best_epoch") != best_epoch
            or completed.get("weights", {}).get("path") != completed_weights_path.name
            or completed.get("weights", {}).get("sha256") != _sha256(completed_weights_path)
            or completed.get("weights", {}).get("bytes") != completed_weights_path.stat().st_size
        ):
            raise RuntimeError("completed member artifacts differ from the recovery checkpoint")
        return completed

    started = time.perf_counter()
    for epoch in range(start_epoch, config.epochs):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(train_indices)
        train_losses = []
        for start in range(0, len(order), config.batch_size):
            indices = order[start : start + config.batch_size]
            image = images[indices].to(device)
            base = base_logits[indices].to(device)
            truth_indices = np.searchsorted(train_indices, indices)
            truth = train_truth[truth_indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            residual = model(torch.cat((image, torch.sigmoid(base)), 1))
            loss = candidate_loss(apply_residuals(base, residual), truth, config=config)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite LamellaRefine training loss")
            loss.backward()
            optimizer.step()
            if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                raise RuntimeError("non-finite LamellaRefine parameter")
            train_losses.append(float(loss.detach()))
        model.eval()
        validation_losses = []
        with torch.inference_mode():
            for start in range(0, len(validation_indices), config.batch_size):
                indices = validation_indices[start : start + config.batch_size]
                image = images[indices].to(device)
                base = base_logits[indices].to(device)
                truth = validation_truth[start : start + config.batch_size].to(device)
                residual = model(torch.cat((image, torch.sigmoid(base)), 1))
                validation_loss = candidate_loss(apply_residuals(base, residual), truth, config=config)
                if not torch.isfinite(validation_loss):
                    raise RuntimeError("non-finite LamellaRefine validation loss")
                validation_losses.append(float(validation_loss))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "validation_loss": float(np.mean(validation_losses)),
        }
        history.append(row)
        if best_epoch is None or _best_epoch(history) == epoch:
            best_epoch = epoch
            best_model = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        checkpoint = {
            "config": config.to_contract(),
            "dataset_sha256": SOURCE_CONTRACT_SHA256,
            "field_archive_sha256": field_manifest["archive"]["sha256"],
            "field_manifest_sha256": (
                _sha256(output / FIELD_MANIFEST) if (output / FIELD_MANIFEST).is_file() else None
            ),
            "working_archive_sha256": field_manifest["working_archive_sha256"],
            "base_hashes": field_manifest["base_member_hashes"],
            "field_binding": _field_binding(output, field_manifest),
            "epoch": epoch,
            "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best_epoch": best_epoch,
            "best_model": best_model,
        }
        atomic_checkpoint_save(checkpoint, checkpoint_path)

    best = load_recovery_checkpoint(
        checkpoint_path,
        config=config,
        dataset_sha256=SOURCE_CONTRACT_SHA256,
        base_hashes=field_manifest["base_member_hashes"],
        field_binding=_field_binding(output, field_manifest),
    )
    model.load_state_dict(best["best_model"])
    weights_path = member_dir / "weights.npz"
    _atomic_npz(
        weights_path,
        **{key: value.detach().cpu().numpy() for key, value in model.state_dict().items()},
    )
    report = {
        "schema": "frothseg.lamella-refine-member/v1",
        "config": config.to_contract(),
        "dataset_sha256": SOURCE_CONTRACT_SHA256,
        "base_member_hashes": field_manifest["base_member_hashes"],
        "best_epoch": int(best["best_epoch"]),
        "best_validation_loss": float(best["history"][int(best["best_epoch"])]["validation_loss"]),
        "history": history,
        "weights": {
            "path": "weights.npz",
            "bytes": weights_path.stat().st_size,
            "sha256": _sha256(weights_path),
        },
        "duration_seconds": round(time.perf_counter() - started, 3),
    }
    atomic_write_json(member_dir / "run.json", report)
    return report


def load_member(output: Path, seed: int, *, device):
    import torch

    member_dir = Path(output) / "members" / f"seed-{seed}"
    report = json.loads((member_dir / "run.json").read_text(encoding="utf-8"))
    if report.get("config") != CandidateConfig(seed).to_contract():
        raise RuntimeError("LamellaRefine member configuration mismatch")
    weights = member_dir / report["weights"]["path"]
    if _sha256(weights) != report["weights"]["sha256"]:
        raise RuntimeError("LamellaRefine member checksum mismatch")
    model = build_model()
    with np.load(weights, allow_pickle=False) as archive:
        model.load_state_dict({key: torch.from_numpy(archive[key]) for key in archive.files})
    return model.to(device).eval(), report


def member_logits(model, images, base_logits, *, device, batch_size=8) -> np.ndarray:
    import torch

    rows = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            image = images[start : start + batch_size].to(device)
            base = base_logits[start : start + batch_size].to(device)
            residual = model(torch.cat((image, torch.sigmoid(base)), 1))
            rows.append(apply_residuals(base, residual).cpu().numpy())
    return np.concatenate(rows)


def calibrate(logits: np.ndarray, cache: Mapping[str, np.ndarray]) -> dict:
    indices = _split_indices(cache, "calibration")
    _, representative_offsets = np.unique(cache["group_ids"][indices], return_index=True)
    representatives = indices[np.sort(representative_offsets)]
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    names = tuple(CALIBRATION_GRID)
    best = None
    trace = []
    for grid_index, values in enumerate(itertools.product(*(CALIBRATION_GRID[name] for name in names))):
        configuration = dict(zip(names, values, strict=True))
        predictions = [decode_oracle(probabilities[index], **configuration) for index in representatives]
        values_ap = [
            mask_ap(prediction, cache["labels"][index])["ap"]
            for prediction, index in zip(predictions, representatives, strict=True)
        ]
        candidate = {
            "configuration": configuration,
            "mean_ap": float(np.mean(values_ap)),
            "zero_instance_groups": sum(int(prediction.max()) == 0 for prediction in predictions),
            "grid_index": grid_index,
        }
        trace.append(candidate)
        if best is None or candidate["mean_ap"] > best["mean_ap"]:
            best = candidate
    return {
        "split": "calibration",
        "n_groups": int(len(representatives)),
        "grid_size": len(trace),
        "trace": trace,
        "trace_sha256": hashlib.sha256(
            json.dumps(trace, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "selected_configuration_sha256": hashlib.sha256(
            json.dumps(best["configuration"], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        **best,
    }


def _sentinel_passes(calibration: Mapping) -> bool:
    return float(calibration["mean_ap"]) >= SENTINEL_AP and int(calibration["zero_instance_groups"]) == 0


def _negative_report(output: Path, *, stage: str, error: BaseException, members: Sequence[Mapping]) -> dict:
    report = {
        "schema": "frothseg.lamella-refine-training/v1",
        "state": "negative-infrastructure",
        "stage": stage,
        "error_class": type(error).__name__,
        "error_message": str(error),
        "members": list(members),
        "test_or_reserve_read": False,
    }
    _write_terminal_report(output, report)
    return report


def _terminal_receipt(output: Path, report_path: Path) -> dict:
    return {
        "schema": "frothseg.lamella-refine-training-seal/v1",
        "report_sha256": _sha256(report_path),
        "training_code_sha256": _sha256(Path(__file__).resolve()),
        "field_manifest_sha256": (
            _sha256(output / FIELD_MANIFEST) if (output / FIELD_MANIFEST).is_file() else None
        ),
    }


def _validate_terminal_report(output: Path, report: Mapping) -> None:
    if report.get("schema") != "frothseg.lamella-refine-training/v1" or report.get("state") not in {
        "trained",
        "negative-sentinel",
        "negative-infrastructure",
    }:
        raise RuntimeError("LamellaRefine terminal report schema/state is invalid")
    if report.get("state") == "trained":
        identity = output / "candidate-identity.json"
        if (
            not identity.is_file()
            or report.get("candidate_identity_sha256") != _sha256(identity)
            or len(report.get("members", ())) != len(SEEDS)
        ):
            raise RuntimeError("trained terminal report is not bound to a complete candidate identity")


def _seal_existing_terminal_report(output: Path) -> dict:
    report_path, receipt_path = output / TRAINING_REPORT, output / TRAINING_RECEIPT
    if not report_path.is_file():
        raise RuntimeError("LamellaRefine terminal report is missing")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    _validate_terminal_report(output, report)
    expected = _terminal_receipt(output, report_path)
    if receipt_path.is_file():
        if json.loads(receipt_path.read_text(encoding="utf-8")) != expected:
            raise RuntimeError("LamellaRefine terminal seal is stale or tampered")
    else:
        atomic_write_json(receipt_path, expected)
    return report


def _write_terminal_report(output: Path, report: Mapping) -> None:
    report_path, receipt_path = output / TRAINING_REPORT, output / TRAINING_RECEIPT
    normalized = json.loads(json.dumps(dict(report), sort_keys=True))
    _validate_terminal_report(output, normalized)
    if receipt_path.exists():
        raise RuntimeError("LamellaRefine training already has an immutable terminal result")
    if report_path.exists():
        if json.loads(report_path.read_text(encoding="utf-8")) != normalized:
            raise RuntimeError("partial LamellaRefine terminal report differs from the requested result")
    else:
        atomic_write_json(report_path, normalized)
    atomic_write_json(receipt_path, _terminal_receipt(output, report_path))


def _write_candidate_identity(
    output: Path,
    *,
    member_reports: Sequence[Mapping],
    member_calibrations: Sequence[Mapping],
    ensemble_calibration: Mapping,
) -> dict:
    identity_path = output / "candidate-identity.json"
    calibration_path = output / "calibration.json"
    calibration_document = {
        "schema": "frothseg.lamella-refine-calibration/v1",
        "members": list(member_calibrations),
        "ensemble": dict(ensemble_calibration),
    }
    normalized_calibration = json.loads(json.dumps(calibration_document, sort_keys=True))
    if calibration_path.exists():
        if json.loads(calibration_path.read_text(encoding="utf-8")) != normalized_calibration:
            raise RuntimeError("partial LamellaRefine calibration differs from the completed run")
    else:
        atomic_write_json(calibration_path, normalized_calibration)
    artifacts = []
    selected = []
    for seed, report in zip(SEEDS, member_reports, strict=True):
        member_dir = output / "members" / f"seed-{seed}"
        checkpoint = member_dir / "epoch-bundle.pt"
        weights = member_dir / report["weights"]["path"]
        run_path = member_dir / "run.json"
        artifacts.extend((checkpoint, weights, run_path))
        selected.append({"seed": seed, "path": str(checkpoint.resolve()), "sha256": _sha256(checkpoint)})
    artifacts.append(calibration_path)
    bindings = [
        {"path": str(path.resolve()), "sha256": _sha256(path), "bytes": path.stat().st_size}
        for path in artifacts
    ]
    resume_payload = [
        {"seed": seed, "history": report["history"], "best_epoch": report["best_epoch"]}
        for seed, report in zip(SEEDS, member_reports, strict=True)
    ]
    identity = {
        "schema": "frothseg.lamella-refine-candidate/v1",
        "method": "lamella_refine",
        "seeds": list(SEEDS),
        "configs": [CandidateConfig(seed).to_contract() for seed in SEEDS],
        "checkpoint_selection": "minimum composite validation loss; first epoch wins ties",
        "resume_history_sha256": hashlib.sha256(
            json.dumps(resume_payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "calibration": dict(ensemble_calibration["configuration"]),
        "selected_checkpoints": selected,
        "artifacts": [str(path.resolve()) for path in artifacts],
        "bindings": bindings,
    }
    normalized_identity = json.loads(json.dumps(identity, sort_keys=True))
    if identity_path.exists():
        existing = json.loads(identity_path.read_text(encoding="utf-8"))
        if existing != normalized_identity:
            raise RuntimeError("partial LamellaRefine candidate identity differs from the completed run")
        return existing
    atomic_write_json(identity_path, normalized_identity)
    return normalized_identity


def run_training(output: Path) -> dict:
    """Run the fixed sentinel-first three-member training and calibration sequence."""

    import torch

    policy = StoragePolicy.production()
    output = policy.validate_output(output)
    if (output / TRAINING_RECEIPT).exists():
        raise RuntimeError("LamellaRefine training already has an immutable terminal result")
    if (output / TRAINING_REPORT).exists():
        return _seal_existing_terminal_report(output)
    try:
        prepare_frozen_fields(output)
        _, fields = load_frozen_fields(output)
        _, cache = verify_working_cache(output)
    except Exception as error:
        _negative_report(output, stage="field-preparation", error=error, members=[])
        raise
    try:
        smoke_report = cuda_smoke(output)
    except Exception as error:
        _negative_report(output, stage="cuda-smoke", error=error, members=[])
        raise
    try:
        device = preflight_cuda(output)
    except Exception as error:
        _negative_report(output, stage="cuda-preflight", error=error, members=[])
        raise
    calibration_indices = _split_indices(cache, "calibration")
    images = torch.from_numpy(cache["images"][calibration_indices].astype(np.float32)[:, None] / 255.0)
    base = torch.from_numpy(fields["base_logits"][calibration_indices])
    member_reports, member_logits_rows, member_calibrations = [], [], []
    calibration_view = {key: value[calibration_indices] for key, value in cache.items()}
    for member_index, seed in enumerate(SEEDS):
        try:
            member_reports.append(train_member(output, seed=seed, resume=True))
        except Exception as error:
            _negative_report(
                output,
                stage=f"training-seed-{seed}",
                error=error,
                members=member_reports,
            )
            raise
        try:
            model, _ = load_member(output, seed, device=device)
            logits = member_logits(model, images, base, device=device)
            member_logits_rows.append(logits)
            del model
            member_calibration = calibrate(logits, calibration_view)
        except Exception as error:
            _negative_report(
                output,
                stage=f"load-infer-calibrate-seed-{seed}",
                error=error,
                members=member_reports,
            )
            raise
        member_calibrations.append({"seed": seed, "calibration": member_calibration})
        if member_index == 0 and not _sentinel_passes(member_calibration):
            report = {
                "schema": "frothseg.lamella-refine-training/v1",
                "state": "negative-sentinel",
                "members": member_reports,
                "smoke": smoke_report,
                "member_calibrations": member_calibrations,
                "remaining_seeds_skipped": list(SEEDS[1:]),
            }
            _write_terminal_report(output, report)
            return report
    try:
        calibration = calibrate(np.mean(member_logits_rows, axis=0), calibration_view)
    except Exception as error:
        _negative_report(output, stage="calibration-ensemble", error=error, members=member_reports)
        raise
    report = {
        "schema": "frothseg.lamella-refine-training/v1",
        "state": "trained",
        "members": member_reports,
        "smoke": smoke_report,
        "member_calibrations": member_calibrations,
        "calibration": calibration,
        "ensemble": "arithmetic mean of corrected member logits",
        "environment": {
            "python": platform.python_version(),
            "sys_executable": sys.executable,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
            "launch_command": "python -m research.frontier.lamella_refine.training",
        },
    }
    try:
        identity = _write_candidate_identity(
            output,
            member_reports=member_reports,
            member_calibrations=member_calibrations,
            ensemble_calibration=calibration,
        )
    except Exception as error:
        _negative_report(output, stage="candidate-identity", error=error, members=member_reports)
        raise
    report["candidate_identity_sha256"] = _sha256(output / "candidate-identity.json")
    report["candidate_resume_history_sha256"] = identity["resume_history_sha256"]
    _write_terminal_report(output, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the fixed LamellaRefine training protocol")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_training(args.output)
    print(json.dumps({"state": report["state"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
