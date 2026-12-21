"""BS-3 execution entrypoints; every CUDA/model path is ordered behind the seal."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Callable

from .protocol import StoragePolicy, require_sealed_before_cuda, validate_spent_capability


def preflight_cuda(output: Path, *, initializer: Callable | None = None):
    """The sole CUDA initialization boundary used by smoke and training."""
    policy = StoragePolicy.production()
    resolved = policy.validate_output(output)
    require_sealed_before_cuda(resolved)
    if initializer is None:

        def initializer():
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; CPU fallback is forbidden")
            return torch.device("cuda")

    return initializer()


def cuda_smoke(output: Path) -> dict:
    """Real BS-3 CUDA smoke entrypoint, intentionally unusable before sealing."""
    from .oracle import decode_oracle
    from .training import _field_binding, load_frozen_fields
    from .working_data import SOURCE_CONTRACT_SHA256, select_split, verify_working_cache

    policy = StoragePolicy.production()
    output = policy.validate_output(output)
    require_sealed_before_cuda(output)
    _, working = verify_working_cache(output)
    field_manifest, fields = load_frozen_fields(output)
    train = select_split(working, "train")
    images_np = train["images"][:2]
    labels_np = train["labels"][:2]
    base_np = fields["base_logits"][working["splits"] == "train"][:2]
    base_hashes = field_manifest["base_member_hashes"]
    device = preflight_cuda(output)
    import torch
    from .model import (
        CALIBRATION_GRID,
        CandidateConfig,
        apply_residuals,
        atomic_checkpoint_save,
        build_model,
        candidate_loss,
        load_recovery_checkpoint,
        training_targets,
    )
    import numpy as np

    config = CandidateConfig(20261216)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    image = torch.from_numpy(images_np.astype(np.float32)[:, None] / 255.0).to(device)
    base = torch.from_numpy(base_np).to(device)
    truth = torch.from_numpy(np.stack([training_targets(labels) for labels in labels_np])).to(device)
    optimizer.zero_grad(set_to_none=True)
    refined = apply_residuals(base, model(torch.cat((image, torch.sigmoid(base)), 1)))
    loss = candidate_loss(refined, truth, config=config)
    loss.backward()
    optimizer.step()
    checkpoint = output / "checkpoints" / "cuda-smoke.pt"
    dataset_sha256 = SOURCE_CONTRACT_SHA256
    atomic_checkpoint_save(
        {
            "config": config.to_contract(),
            "dataset_sha256": dataset_sha256,
            "base_hashes": base_hashes,
            "field_binding": _field_binding(output, field_manifest),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": 1,
        },
        checkpoint,
    )
    load_recovery_checkpoint(
        checkpoint,
        config=config,
        dataset_sha256=dataset_sha256,
        base_hashes=base_hashes,
        field_binding=_field_binding(output, field_manifest),
    )
    configuration = {name: values[0] for name, values in CALIBRATION_GRID.items()}
    decoded = [decode_oracle(torch.sigmoid(row).detach().cpu().numpy(), **configuration) for row in refined]
    if any(mask.shape != labels_np[index].shape for index, mask in enumerate(decoded)):
        raise RuntimeError("CUDA smoke decoder shape mismatch")
    report = {
        "schema": "frothseg.lamella-refine-cuda-smoke/v1",
        "passed": True,
        "device": str(device),
        "loss": float(loss.detach()),
        "interpreter": __import__("sys").executable,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device),
        "field_binding": _field_binding(output, field_manifest),
    }
    from .protocol import atomic_write_json

    report_path = output / "cuda-smoke.json"
    atomic_write_json(report_path, report)
    atomic_write_json(
        output / "cuda-smoke.seal.json",
        {
            "schema": "frothseg.lamella-refine-cuda-smoke-seal/v1",
            "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "field_binding": report["field_binding"],
        },
    )
    return report


def verify_cuda_smoke(output: Path, *, field_binding: dict) -> dict:
    report_path, seal_path = Path(output) / "cuda-smoke.json", Path(output) / "cuda-smoke.seal.json"
    if not report_path.is_file() or not seal_path.is_file():
        raise RuntimeError("passed sealed CUDA smoke evidence is required before training")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if (
        seal.get("report_sha256") != hashlib.sha256(report_path.read_bytes()).hexdigest()
        or seal.get("field_binding") != field_binding
        or report.get("field_binding") != field_binding
        or report.get("passed") is not True
    ):
        raise RuntimeError("CUDA smoke evidence is stale, failed, or tampered")
    return report


def load_confirmation_models(output: Path, *, capability: str, loader: Callable):
    """Real confirmation model-loading boundary; it cannot precede the burn."""
    policy = StoragePolicy.production()
    resolved = policy.validate_output(output)
    validate_spent_capability(resolved, capability)
    return loader()
