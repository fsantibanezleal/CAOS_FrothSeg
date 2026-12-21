"""Frozen LamellaRefine architecture, loss, targets, and recovery contract."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence
import os
import numpy as np
from scipy import ndimage as ndi

SEEDS = (20261216, 20261217, 20261218)
CALIBRATION_GRID = {
    "foreground_threshold": (0.5, 0.6),
    "boundary_threshold": (0.5, 0.65),
    "marker_threshold": (0.10, 0.15, 0.20),
    "min_distance": (2, 3),
    "center_weight": (0.25, 0.50, 0.75),
    "seam_weight": (0.50, 0.75, 1.00),
}


@dataclass(frozen=True)
class CandidateConfig:
    seed: int
    epochs: int = 80
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    base_channels: int = 24
    batch_size: int = 8
    device: str = "cuda"
    augmentation: str = "none"
    boundary_positive_weight: float = 4.0
    distance_loss_weight: float = 2.0
    center_positive_weight: float = 6.0
    seam_loss_weight: float = 2.0
    seam_positive_weight: float = 8.0
    epoch_order: str = "default_rng(seed + epoch)"

    def __post_init__(self) -> None:
        frozen = {
            "epochs": 80,
            "learning_rate": 3e-4,
            "weight_decay": 1e-4,
            "base_channels": 24,
            "batch_size": 8,
            "device": "cuda",
            "augmentation": "none",
            "boundary_positive_weight": 4.0,
            "distance_loss_weight": 2.0,
            "center_positive_weight": 6.0,
            "seam_loss_weight": 2.0,
            "seam_positive_weight": 8.0,
            "epoch_order": "default_rng(seed + epoch)",
        }
        actual = {name: getattr(self, name) for name in frozen}
        if self.seed not in SEEDS or actual != frozen:
            raise ValueError("LamellaRefine configuration differs from the preregistered trajectory")

    def to_contract(self) -> dict:
        return {
            **asdict(self),
            "calibration_grid": {k: list(v) for k, v in CALIBRATION_GRID.items()},
            "checkpoint_selection": "minimum composite validation loss; first epoch wins ties",
        }


def _build_model(base_channels: int):
    from torch import nn

    class Block(nn.Module):
        def __init__(self, dilation: int):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(base_channels, base_channels, 3, padding=dilation, dilation=dilation, bias=False),
                nn.BatchNorm2d(base_channels),
                nn.SiLU(),
                nn.Conv2d(base_channels, base_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_channels),
            )
            self.activation = nn.SiLU()

        def forward(self, x):
            return self.activation(x + self.body(x))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(5, base_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_channels),
                nn.SiLU(),
            )
            self.blocks = nn.Sequential(Block(1), Block(2))
            self.head = nn.Conv2d(base_channels, 5, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def forward(self, x):
            return self.head(self.blocks(self.stem(x)))

    return Model()


def build_model():
    """Build only the preregistered 24-channel production architecture."""

    return _build_model(24)


def apply_residuals(base_logits, residual_logits):
    import torch

    if (
        base_logits.ndim != 4
        or base_logits.shape[1] != 4
        or residual_logits.shape[1] != 5
        or base_logits.shape[0] != residual_logits.shape[0]
        or base_logits.shape[2:] != residual_logits.shape[2:]
    ):
        raise ValueError("expected aligned base N x 4 and residual N x 5 logits")
    return torch.cat((base_logits + residual_logits[:, :4], residual_logits[:, 4:]), 1)


def exact_seam_target(labels: np.ndarray) -> np.ndarray:
    seam = np.zeros(labels.shape, bool)
    h = labels[:, 1:] != labels[:, :-1]
    seam[:, 1:] |= h & (labels[:, 1:] > 0)
    seam[:, :-1] |= h & (labels[:, :-1] > 0)
    v = labels[1:] != labels[:-1]
    seam[1:] |= v & (labels[1:] > 0)
    seam[:-1] |= v & (labels[:-1] > 0)
    return seam.astype(np.float32)


def training_targets(labels: np.ndarray) -> np.ndarray:
    fg = labels > 0
    boundary = np.zeros_like(fg)
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[1:] |= labels[1:] != labels[:-1]
    boundary = ndi.binary_dilation(boundary & fg, iterations=1) & fg
    distance = ndi.distance_transform_edt(fg & ~boundary).astype(np.float32)
    positive = distance[distance > 0]
    distance = np.clip(
        distance / max(float(np.percentile(positive, 99)) if positive.size else 1.0, 1.0), 0, 1
    )
    center = np.zeros_like(distance)
    for iid in np.unique(labels)[1:]:
        inside = ndi.distance_transform_edt(labels == iid)
        center[np.unravel_index(int(np.argmax(inside)), inside.shape)] = 1
    center = ndi.gaussian_filter(center, 1.25)
    if center.max() > 0:
        center /= center.max()
    return np.stack((fg, boundary, distance, center, exact_seam_target(labels))).astype(np.float32)


def _dice(logit, truth):
    import torch

    p = torch.sigmoid(logit)
    return 1 - ((2 * (p * truth).sum((1, 2)) + 1) / (p.sum((1, 2)) + truth.sum((1, 2)) + 1)).mean()


def candidate_loss(logits, truth, *, config: CandidateConfig | None = None):
    import torch
    from torch.nn import functional as F

    if logits.shape != truth.shape or logits.shape[1] != 5:
        raise ValueError("expected identical N x 5 logits and truth")
    c = config or CandidateConfig(SEEDS[0])
    fg = F.binary_cross_entropy_with_logits(logits[:, 0], truth[:, 0]) + _dice(logits[:, 0], truth[:, 0])
    bd = (
        F.binary_cross_entropy_with_logits(logits[:, 1], truth[:, 1], reduction="none")
        * (1 + c.boundary_positive_weight * truth[:, 1])
    ).mean()
    dist = F.smooth_l1_loss(torch.sigmoid(logits[:, 2]), truth[:, 2])
    ctr = (
        F.binary_cross_entropy_with_logits(logits[:, 3], truth[:, 3], reduction="none")
        * (1 + c.center_positive_weight * truth[:, 3])
    ).mean()
    seam = (
        F.binary_cross_entropy_with_logits(logits[:, 4], truth[:, 4], reduction="none")
        * (1 + c.seam_positive_weight * truth[:, 4])
    ).mean() + _dice(logits[:, 4], truth[:, 4])
    return fg + bd + c.distance_loss_weight * dist + ctr + c.seam_loss_weight * seam


def assert_resume_compatible(
    stored: Mapping,
    *,
    config: CandidateConfig,
    dataset_sha256: str,
    base_hashes: Sequence[str],
    field_binding: Mapping | None = None,
) -> None:
    expected = {
        "config": config.to_contract(),
        "dataset_sha256": dataset_sha256,
        "base_hashes": list(base_hashes),
    }
    if field_binding is not None:
        expected["field_binding"] = dict(field_binding)
    if {k: stored.get(k) for k in expected} != expected:
        raise RuntimeError("checkpoint trajectory contract differs from requested run")
    if "history" not in stored:
        return
    history = stored.get("history")
    epoch = stored.get("epoch")
    best_epoch = stored.get("best_epoch")
    if (
        not isinstance(epoch, int)
        or epoch < 0
        or epoch >= config.epochs
        or not isinstance(history, list)
        or len(history) != epoch + 1
    ):
        raise RuntimeError("checkpoint epoch/history continuity is invalid")
    validation = []
    for expected_epoch, row in enumerate(history):
        if not isinstance(row, Mapping) or row.get("epoch") != expected_epoch:
            raise RuntimeError("checkpoint epoch/history continuity is invalid")
        try:
            train_loss = float(row["train_loss"])
            validation_loss = float(row["validation_loss"])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("checkpoint history loss contract is invalid") from error
        if not np.isfinite(train_loss) or not np.isfinite(validation_loss):
            raise RuntimeError("checkpoint history contains a non-finite loss")
        validation.append(validation_loss)
    expected_best = min(range(len(validation)), key=lambda index: (validation[index], index))
    if best_epoch != expected_best:
        raise RuntimeError("checkpoint best epoch differs from the first validation minimum")
    model = stored.get("model")
    best_model = stored.get("best_model")
    optimizer = stored.get("optimizer")
    if (
        not isinstance(model, Mapping)
        or not model
        or not isinstance(best_model, Mapping)
        or set(best_model) != set(model)
        or not isinstance(optimizer, Mapping)
        or not optimizer
    ):
        raise RuntimeError("checkpoint recovery state is incomplete")


def _validated_checkpoint_path(path: Path) -> Path:
    from .protocol import StoragePolicy

    policy = StoragePolicy.production()
    output = policy.validate_output(Path(policy.training_root) / "n3-lamella-refine")
    resolved = Path(path).resolve()
    if output not in resolved.parents:
        raise RuntimeError("checkpoint path escapes the validated BS-3 output root")
    return resolved


def _atomic_checkpoint_save(document: Mapping, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(dict(document), tmp)
        with tmp.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        try:
            descriptor = os.open(path.parent, os.O_RDONLY)
            os.fsync(descriptor)
            os.close(descriptor)
        except OSError:
            pass
    finally:
        tmp.unlink(missing_ok=True)


def atomic_checkpoint_save(document: Mapping, path: Path) -> None:
    _atomic_checkpoint_save(document, _validated_checkpoint_path(path))


def load_recovery_checkpoint(
    path: Path,
    *,
    config: CandidateConfig,
    dataset_sha256: str,
    base_hashes: Sequence[str],
    field_binding: Mapping | None = None,
) -> dict:
    import torch

    path = _validated_checkpoint_path(path)
    document = torch.load(path, map_location="cpu", weights_only=False)
    assert_resume_compatible(
        document,
        config=config,
        dataset_sha256=dataset_sha256,
        base_hashes=base_hashes,
        field_binding=field_binding,
    )
    return document
