"""BS-3 execution entrypoints; every CUDA/model path is ordered behind the seal."""

from __future__ import annotations
from pathlib import Path
from typing import Callable

from .protocol import StoragePolicy, require_sealed_before_cuda, validate_spent_capability


def preflight_cuda(
    output: Path, *, initializer: Callable | None = None, storage_policy: StoragePolicy | None = None
):
    """The sole CUDA initialization boundary used by smoke and training."""
    policy = storage_policy or StoragePolicy.production()
    resolved = policy.validate_output(output)
    require_sealed_before_cuda(resolved)
    if initializer is None:

        def initializer():
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; CPU fallback is forbidden")
            return torch.device("cuda")

    return initializer()


def cuda_smoke(output: Path, *, storage_policy: StoragePolicy | None = None) -> dict:
    """Real BS-3 CUDA smoke entrypoint, intentionally unusable before sealing."""
    device = preflight_cuda(output, storage_policy=storage_policy)
    import torch
    from .model import CandidateConfig, apply_residuals, build_model, candidate_loss, training_targets
    import numpy as np

    model = build_model(base_channels=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    image = torch.zeros((2, 1, 32, 32), device=device)
    base = torch.zeros((2, 4, 32, 32), device=device)
    truth = torch.from_numpy(np.stack([training_targets(np.zeros((32, 32), np.int32))] * 2)).to(device)
    optimizer.zero_grad(set_to_none=True)
    loss = candidate_loss(
        apply_residuals(base, model(torch.cat((image, torch.sigmoid(base)), 1))),
        truth,
        config=CandidateConfig(20261216, base_channels=4),
    )
    loss.backward()
    optimizer.step()
    return {
        "device": str(device),
        "loss": float(loss.detach()),
        "interpreter": __import__("sys").executable,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device),
    }


def load_confirmation_models(
    output: Path, *, capability: str, loader: Callable, storage_policy: StoragePolicy | None = None
):
    """Real confirmation model-loading boundary; it cannot precede the burn."""
    policy = storage_policy or StoragePolicy.production()
    resolved = policy.validate_output(output)
    validate_spent_capability(resolved, capability)
    return loader()
