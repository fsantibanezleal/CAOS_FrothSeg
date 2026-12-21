"""Deterministic, resumable AffinityGraph training and calibration."""

from __future__ import annotations

import itertools
import json
import os
import random
from pathlib import Path
from typing import Mapping

import numpy as np

from research.frontier.instance_vector.oracle import n1_probabilities

from .model import (
    CALIBRATION_GRID,
    SEEDS,
    CandidateConfig,
    assert_resume_compatible,
    build_model,
    candidate_loss,
    decode_instances,
    prediction_fields,
    training_targets,
)
from .protocol import StoragePolicy, _sha256, atomic_write_json, verify_oracle, verify_sealed_surface
from .working_data import build_working_cache, verify_working_cache

FIELD_ARCHIVE = "frozen-n1-fields.npz"
FIELD_MANIFEST = "frozen-n1-fields.json"
FIELD_SEAL = "frozen-n1-fields.seal.json"
TRAINING_REPORT = "training-run.json"
TRAINING_SEAL = "training-run.seal.json"
SENTINEL_AP = 0.50
CUDA_SMOKE = "cuda-smoke.json"
CUDA_SMOKE_SEAL = "cuda-smoke.seal.json"


def _atomic_torch(document: Mapping, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(dict(document), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_frozen_fields(output: Path) -> dict:
    output = StoragePolicy.production().validate_output(output)
    if (output / FIELD_SEAL).is_file():
        return load_frozen_fields(output)[0]
    _, cache = verify_working_cache(output)
    probabilities, hashes = n1_probabilities(cache["images"])
    logits = np.log(np.clip(probabilities, 1e-6, 1 - 1e-6) / np.clip(1 - probabilities, 1e-6, 1))
    temporary = output / f"{FIELD_ARCHIVE}.{os.getpid()}.tmp.npz"
    np.savez_compressed(temporary, logits=logits.astype(np.float32))
    os.replace(temporary, output / FIELD_ARCHIVE)
    manifest = {
        "schema": "frothseg.affinity-graph-frozen-n1-fields/v1",
        "archive": {
            "path": FIELD_ARCHIVE,
            "sha256": _sha256(output / FIELD_ARCHIVE),
            "bytes": (output / FIELD_ARCHIVE).stat().st_size,
        },
        "shape": list(logits.shape),
        "dtype": "float32",
        "base_member_hashes": hashes,
        "working_cache_sha256": _sha256(output / "working-learned-v2-192.npz"),
    }
    atomic_write_json(output / FIELD_MANIFEST, manifest)
    atomic_write_json(
        output / FIELD_SEAL,
        {
            "schema": "frothseg.affinity-graph-field-seal/v1",
            "manifest_sha256": _sha256(output / FIELD_MANIFEST),
            "archive_sha256": manifest["archive"]["sha256"],
        },
    )
    return manifest


def load_frozen_fields(output: Path) -> tuple[dict, np.ndarray]:
    output = Path(output)
    manifest_path = output / FIELD_MANIFEST
    seal_path = output / FIELD_SEAL
    archive_path = output / FIELD_ARCHIVE
    if not all(path.is_file() for path in (manifest_path, seal_path, archive_path)):
        raise RuntimeError("sealed N1 field cache is missing")
    manifest = json.loads(manifest_path.read_text())
    seal = json.loads(seal_path.read_text())
    if seal.get("manifest_sha256") != _sha256(manifest_path):
        raise RuntimeError("N1 field manifest is stale or tampered")
    if seal.get("archive_sha256") != _sha256(archive_path):
        raise RuntimeError("N1 field archive is stale or tampered")
    with np.load(archive_path, allow_pickle=False) as archive:
        logits = archive["logits"]
    if logits.shape != (320, 4, 192, 192) or logits.dtype != np.float32:
        raise RuntimeError("N1 field cache array contract mismatch")
    return manifest, logits


def _seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def cuda_smoke(output: Path) -> dict:
    import torch

    output = StoragePolicy.production().validate_output(output)
    verify_oracle(output)
    report_path = output / CUDA_SMOKE
    seal_path = output / CUDA_SMOKE_SEAL
    if seal_path.is_file():
        report = json.loads(report_path.read_text())
        seal = json.loads(seal_path.read_text())
        if seal.get("report_sha256") != _sha256(report_path) or not report.get("passed"):
            raise RuntimeError("N5 CUDA smoke receipt is stale or failed")
        return report
    if report_path.exists():
        raise RuntimeError("partial N5 CUDA smoke evidence exists")
    if not torch.cuda.is_available():
        raise RuntimeError("N5 CUDA smoke requires an available CUDA device")
    _seed(SEEDS[0])
    model = build_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    inputs = torch.zeros((1, 5, 32, 32), device="cuda")
    truth = torch.zeros((1, 3, 32, 32), device="cuda")
    optimizer.zero_grad(set_to_none=True)
    loss = candidate_loss(model(inputs), truth, config=CandidateConfig(SEEDS[0]))
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    value = float(loss.detach().cpu())
    if not np.isfinite(value):
        raise RuntimeError("N5 CUDA smoke produced a non-finite loss")
    report = {
        "schema": "frothseg.affinity-graph-cuda-smoke/v1",
        "passed": True,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "loss": value,
        "oracle_seal_sha256": _sha256(output / "oracle-diagnostic.seal.json"),
    }
    atomic_write_json(report_path, report)
    atomic_write_json(
        seal_path,
        {
            "schema": "frothseg.affinity-graph-cuda-smoke-seal/v1",
            "report_sha256": _sha256(report_path),
        },
    )
    return report


def _inputs(images, base_logits, indices, *, device):
    import torch

    gray = torch.from_numpy(images[indices].astype(np.float32)[:, None] / 255.0)
    fields = torch.sigmoid(torch.from_numpy(base_logits[indices]))
    return torch.cat((gray, fields), 1).to(device)


def _truth(labels, indices, *, device):
    import torch

    targets = np.stack([training_targets(labels[index]) for index in indices])
    return torch.from_numpy(targets).to(device)


def train_member(output: Path, *, seed: int, resume: bool = True) -> dict:
    import torch

    output = StoragePolicy.production().validate_output(output)
    verify_oracle(output)
    smoke_path = output / CUDA_SMOKE
    smoke_seal = output / CUDA_SMOKE_SEAL
    if not smoke_path.is_file() or not smoke_seal.is_file():
        raise RuntimeError("authenticated N5 CUDA smoke is required before training")
    if json.loads(smoke_seal.read_text()).get("report_sha256") != _sha256(smoke_path):
        raise RuntimeError("authenticated N5 CUDA smoke is stale")
    manifest, cache = verify_working_cache(output)
    field_manifest, base_logits = load_frozen_fields(output)
    config = CandidateConfig(seed)
    _seed(seed)
    device = torch.device(config.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("N5 training requires CUDA")
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    member = output / "members" / f"seed-{seed}"
    member.mkdir(parents=True, exist_ok=True)
    recovery_path = member / "recovery.pt"
    selected_path = member / "selected.pt"
    start = 0
    history = []
    best_epoch = None
    best_loss = float("inf")
    best_model = None
    if recovery_path.exists() and resume:
        state = torch.load(recovery_path, map_location="cpu", weights_only=False)
        assert_resume_compatible(
            state,
            config=config,
            dataset_sha256=manifest["archive"]["sha256"],
            base_hashes=field_manifest["base_member_hashes"],
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_epoch = state["best_epoch"]
        best_model = state["best_model"]
        best_loss = float(history[best_epoch]["validation_loss"])
        start = int(state["epoch"]) + 1
    train_indices = np.flatnonzero(cache["splits"] == "train")
    validation_indices = np.flatnonzero(cache["splits"] == "validation")
    for epoch in range(start, config.epochs):
        order = np.random.default_rng(seed + epoch).permutation(train_indices)
        model.train()
        train_losses = []
        for batch_start in range(0, len(order), config.batch_size):
            indices = order[batch_start : batch_start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = candidate_loss(
                model(_inputs(cache["images"], base_logits, indices, device=device)),
                _truth(cache["labels"], indices, device=device),
                config=config,
            )
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        validation_losses = []
        with torch.inference_mode():
            for batch_start in range(0, len(validation_indices), config.batch_size):
                indices = validation_indices[batch_start : batch_start + config.batch_size]
                loss = candidate_loss(
                    model(_inputs(cache["images"], base_logits, indices, device=device)),
                    _truth(cache["labels"], indices, device=device),
                    config=config,
                )
                validation_losses.append(float(loss.cpu()))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "validation_loss": float(np.mean(validation_losses)),
        }
        history.append(row)
        if row["validation_loss"] < best_loss:
            best_loss = row["validation_loss"]
            best_epoch = epoch
            best_model = {name: value.detach().cpu() for name, value in model.state_dict().items()}
        state = {
            "config": config.to_contract(),
            "dataset_sha256": manifest["archive"]["sha256"],
            "base_hashes": field_manifest["base_member_hashes"],
            "epoch": epoch,
            "history": history,
            "best_epoch": best_epoch,
            "model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            "best_model": best_model,
            "optimizer": optimizer.state_dict(),
        }
        _atomic_torch(state, recovery_path)
    selected = {
        "seed": seed,
        "config": config.to_contract(),
        "best_epoch": best_epoch,
        "history": history,
        "model": best_model,
    }
    _atomic_torch(selected, selected_path)
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "selected": str(selected_path.resolve()),
        "sha256": _sha256(selected_path),
    }


def load_member(output: Path, seed: int, *, device):
    import torch

    path = Path(output) / "members" / f"seed-{seed}" / "selected.pt"
    document = torch.load(path, map_location="cpu", weights_only=False)
    if document.get("config") != CandidateConfig(seed).to_contract():
        raise RuntimeError("selected N5 member configuration mismatch")
    model = build_model()
    model.load_state_dict(document["model"])
    return model.to(device).eval()


def predict_fields(model, images, base_logits, *, device, batch_size=8) -> np.ndarray:
    import torch

    output = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            indices = np.arange(start, min(start + batch_size, len(images)))
            output.append(
                prediction_fields(
                    model(_inputs(images, base_logits, indices, device=device))
                ).cpu().numpy()
            )
    return np.concatenate(output)


def calibrate(fields: np.ndarray, cache: Mapping[str, np.ndarray]) -> dict:
    from fslab.science.segment import mask_ap

    indices = np.flatnonzero(cache["splits"] == "calibration")
    if fields.shape[0] != len(cache["images"]):
        raise ValueError("calibration fields must cover the entire working cache")
    names = tuple(CALIBRATION_GRID)
    best = {"mean_ap": -1.0, "configuration": None, "zero_instance_groups": None}
    for values in itertools.product(*(CALIBRATION_GRID[name] for name in names)):
        configuration = dict(zip(names, values, strict=True))
        predictions = [decode_instances(fields[index], **configuration) for index in indices]
        mean_ap = float(
            np.mean(
                [
                    mask_ap(prediction, cache["labels"][index])["ap"]
                    for prediction, index in zip(predictions, indices, strict=True)
                ]
            )
        )
        zero_groups = len(
            {
                str(cache["group_ids"][index])
                for prediction, index in zip(predictions, indices, strict=True)
                if not prediction.max()
            }
        )
        if mean_ap > best["mean_ap"]:
            best = {
                "mean_ap": mean_ap,
                "configuration": configuration,
                "zero_instance_groups": zero_groups,
            }
    return best


def run_training(output: Path) -> dict:
    import torch

    output = StoragePolicy.production().validate_output(output)
    verify_sealed_surface(output)
    verify_oracle(output)
    build_working_cache(output)
    prepare_frozen_fields(output)
    smoke = cuda_smoke(output)
    _, cache = verify_working_cache(output)
    _, base_logits = load_frozen_fields(output)
    members = []
    calibrations = []
    member_fields = []
    for index, seed in enumerate(SEEDS):
        member = train_member(output, seed=seed)
        model = load_member(output, seed, device=torch.device("cuda"))
        fields = predict_fields(model, cache["images"], base_logits, device=torch.device("cuda"))
        calibration = calibrate(fields, cache)
        if index == 0 and (
            calibration["mean_ap"] < SENTINEL_AP or calibration["zero_instance_groups"]
        ):
            report = {
                "schema": "frothseg.affinity-graph-training/v1",
                "state": "negative-sentinel",
                "cuda_smoke": smoke,
                "members": [member],
                "member_calibrations": [calibration],
            }
            atomic_write_json(output / TRAINING_REPORT, report)
            atomic_write_json(
                output / TRAINING_SEAL,
                {"report_sha256": _sha256(output / TRAINING_REPORT)},
            )
            return report
        members.append(member)
        calibrations.append(calibration)
        member_fields.append(fields)
    ensemble_fields = np.mean(np.stack(member_fields), axis=0)
    ensemble = calibrate(ensemble_fields, cache)
    artifacts = [member["selected"] for member in members]
    identity = {
        "schema": "frothseg.affinity-graph-candidate/v1",
        "method": "affinity_graph",
        "seeds": list(SEEDS),
        "configs": [CandidateConfig(seed).to_contract() for seed in SEEDS],
        "checkpoint_selection": "minimum composite validation loss; first epoch wins ties",
        "calibration": ensemble["configuration"],
        "selected_checkpoints": members,
        "artifacts": artifacts,
        "bindings": [
            {"path": path, "sha256": _sha256(Path(path)), "bytes": Path(path).stat().st_size}
            for path in artifacts
        ],
    }
    atomic_write_json(output / "candidate-identity.json", identity)
    report = {
        "schema": "frothseg.affinity-graph-training/v1",
        "state": "trained",
        "cuda_smoke": smoke,
        "members": members,
        "member_calibrations": calibrations,
        "ensemble_calibration": ensemble,
        "candidate_identity_sha256": _sha256(output / "candidate-identity.json"),
    }
    atomic_write_json(output / TRAINING_REPORT, report)
    atomic_write_json(
        output / TRAINING_SEAL,
        {
            "schema": "frothseg.affinity-graph-training-seal/v1",
            "report_sha256": _sha256(output / TRAINING_REPORT),
            "identity_sha256": report["candidate_identity_sha256"],
        },
    )
    return report
