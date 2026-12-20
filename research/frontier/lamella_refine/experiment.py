"""BS-3 execution entrypoints; every CUDA/model path is ordered behind the seal."""

from __future__ import annotations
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
    from .oracle import LEARNED_V2_PATH, _n1_probabilities
    from fslab.learning.data_cache import load_cache, select_split

    policy = StoragePolicy.production()
    output = policy.validate_output(output)
    require_sealed_before_cuda(output)
    train = select_split(load_cache(LEARNED_V2_PATH), "train")
    images_np = train["images"][:2]
    labels_np = train["labels"][:2]
    base_probabilities, base_hashes = _n1_probabilities(images_np)
    device = preflight_cuda(output)
    import torch
    from fslab.learning.multitask_models import probabilities_to_instances
    from .model import (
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
    clipped = np.clip(base_probabilities, 1e-6, 1 - 1e-6)
    base = torch.from_numpy(np.log(clipped / (1 - clipped)).astype(np.float32)).to(device)
    truth = torch.from_numpy(np.stack([training_targets(labels) for labels in labels_np])).to(device)
    optimizer.zero_grad(set_to_none=True)
    refined = apply_residuals(base, model(torch.cat((image, torch.sigmoid(base)), 1)))
    loss = candidate_loss(refined, truth, config=config)
    loss.backward()
    optimizer.step()
    checkpoint = output / "checkpoints" / "cuda-smoke.pt"
    dataset_sha256 = __import__("hashlib").sha256(LEARNED_V2_PATH.read_bytes()).hexdigest()
    atomic_checkpoint_save(
        {
            "config": config.to_contract(),
            "dataset_sha256": dataset_sha256,
            "base_hashes": base_hashes,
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
    )
    decoded = [probabilities_to_instances(torch.sigmoid(row[:4]).detach().cpu().numpy()) for row in refined]
    if any(mask.shape != labels_np[index].shape for index, mask in enumerate(decoded)):
        raise RuntimeError("CUDA smoke decoder shape mismatch")
    return {
        "device": str(device),
        "loss": float(loss.detach()),
        "interpreter": __import__("sys").executable,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device),
    }


def load_confirmation_models(output: Path, *, capability: str, loader: Callable):
    """Real confirmation model-loading boundary; it cannot precede the burn."""
    policy = StoragePolicy.production()
    resolved = policy.validate_output(output)
    validate_spent_capability(resolved, capability)
    return loader()
