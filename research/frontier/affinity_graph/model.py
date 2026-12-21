"""Frozen AffinityGraph representation, network, loss, and graph decoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

SEEDS = (20261230, 20261231, 20261232)
CALIBRATION_GRID = {
    "foreground_threshold": (0.5, 0.6),
    "affinity_threshold": (0.5, 0.6, 0.7),
    "minimum_instance_size": (5, 8),
}


@dataclass(frozen=True)
class CandidateConfig:
    seed: int
    epochs: int = 100
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    base_channels: int = 32
    batch_size: int = 8
    device: str = "cuda"
    augmentation: str = "none"
    foreground_loss_weight: float = 1.0
    affinity_loss_weight: float = 4.0
    consistency_loss_weight: float = 1.0
    epoch_order: str = "default_rng(seed + epoch)"

    def __post_init__(self) -> None:
        expected = {
            "epochs": 100,
            "learning_rate": 2e-4,
            "weight_decay": 1e-4,
            "base_channels": 32,
            "batch_size": 8,
            "device": "cuda",
            "augmentation": "none",
            "foreground_loss_weight": 1.0,
            "affinity_loss_weight": 4.0,
            "consistency_loss_weight": 1.0,
            "epoch_order": "default_rng(seed + epoch)",
        }
        if self.seed not in SEEDS or any(getattr(self, key) != value for key, value in expected.items()):
            raise ValueError("AffinityGraph configuration differs from the preregistered trajectory")

    def to_contract(self) -> dict:
        return {
            **asdict(self),
            "calibration_grid": {key: list(value) for key, value in CALIBRATION_GRID.items()},
            "checkpoint_selection": "minimum composite validation loss; first epoch wins ties",
        }


def build_model():
    """Construct the frozen three-level residual encoder-decoder."""

    import torch
    from torch import nn

    class ResidualBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
            )
            self.activation = nn.SiLU()

        def forward(self, tensor):
            return self.activation(tensor + self.body(tensor))

    class AffinityGraphNet(nn.Module):
        def __init__(self):
            super().__init__()
            widths = (32, 64, 128)
            self.stem = nn.Sequential(
                nn.Conv2d(5, widths[0], 3, padding=1, bias=False),
                nn.BatchNorm2d(widths[0]),
                nn.SiLU(),
            )
            self.enc1 = ResidualBlock(widths[0])
            self.down1 = nn.Conv2d(widths[0], widths[1], 3, stride=2, padding=1)
            self.enc2 = ResidualBlock(widths[1])
            self.down2 = nn.Conv2d(widths[1], widths[2], 3, stride=2, padding=1)
            self.bottleneck = ResidualBlock(widths[2])
            self.up2 = nn.ConvTranspose2d(widths[2], widths[1], 2, stride=2)
            self.dec2 = nn.Sequential(
                nn.Conv2d(widths[1] * 2, widths[1], 3, padding=1),
                nn.SiLU(),
                ResidualBlock(widths[1]),
            )
            self.up1 = nn.ConvTranspose2d(widths[1], widths[0], 2, stride=2)
            self.dec1 = nn.Sequential(
                nn.Conv2d(widths[0] * 2, widths[0], 3, padding=1),
                nn.SiLU(),
                ResidualBlock(widths[0]),
            )
            self.head = nn.Conv2d(widths[0], 3, 1)

        def forward(self, tensor):
            one = self.enc1(self.stem(tensor))
            two = self.enc2(self.down1(one))
            center = self.bottleneck(self.down2(two))
            up_two = self.up2(center)
            if up_two.shape[-2:] != two.shape[-2:]:
                up_two = torch.nn.functional.interpolate(
                    up_two, size=two.shape[-2:], mode="bilinear", align_corners=False
                )
            two_out = self.dec2(torch.cat((up_two, two), 1))
            up_one = self.up1(two_out)
            if up_one.shape[-2:] != one.shape[-2:]:
                up_one = torch.nn.functional.interpolate(
                    up_one, size=one.shape[-2:], mode="bilinear", align_corners=False
                )
            return self.head(self.dec1(torch.cat((up_one, one), 1)))

    return AffinityGraphNet()


def training_targets(labels: np.ndarray) -> np.ndarray:
    """Return exact foreground, right-affinity, and down-affinity targets."""

    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be one integer H x W instance map")
    foreground = labels > 0
    right = np.zeros(labels.shape, np.float32)
    down = np.zeros(labels.shape, np.float32)
    right[:, :-1] = (
        (labels[:, :-1] > 0)
        & (labels[:, :-1] == labels[:, 1:])
    )
    down[:-1, :] = (
        (labels[:-1, :] > 0)
        & (labels[:-1, :] == labels[1:, :])
    )
    return np.stack((foreground.astype(np.float32), right, down))


def prediction_fields(logits):
    if logits.ndim != 4 or logits.shape[1] != 3:
        raise ValueError("expected N x 3 logits")
    return logits.sigmoid()


def candidate_loss(logits, truth, *, config: CandidateConfig | None = None):
    """Frozen foreground, affinity, and affinity-boundary consistency objective."""

    import torch
    from torch.nn import functional

    if logits.shape != truth.shape or logits.ndim != 4 or logits.shape[1] != 3:
        raise ValueError("expected identical N x 3 logits and targets")
    cfg = config or CandidateConfig(SEEDS[0])
    foreground = functional.binary_cross_entropy_with_logits(logits[:, 0], truth[:, 0])
    right_valid = torch.maximum(truth[:, 0, :, :-1], truth[:, 0, :, 1:])
    down_valid = torch.maximum(truth[:, 0, :-1, :], truth[:, 0, 1:, :])
    right_raw = functional.binary_cross_entropy_with_logits(
        logits[:, 1, :, :-1], truth[:, 1, :, :-1], reduction="none"
    )
    down_raw = functional.binary_cross_entropy_with_logits(
        logits[:, 2, :-1, :], truth[:, 2, :-1, :], reduction="none"
    )
    right = (right_raw * right_valid).sum() / right_valid.sum().clamp_min(1)
    down = (down_raw * down_valid).sum() / down_valid.sum().clamp_min(1)
    fields = prediction_fields(logits)
    right_consistency = functional.smooth_l1_loss(
        fields[:, 1, :, :-1], truth[:, 1, :, :-1], reduction="none"
    )
    down_consistency = functional.smooth_l1_loss(
        fields[:, 2, :-1, :], truth[:, 2, :-1, :], reduction="none"
    )
    consistency = (right_consistency * right_valid).sum() / right_valid.sum().clamp_min(1)
    consistency = consistency + (down_consistency * down_valid).sum() / down_valid.sum().clamp_min(1)
    affinity = (right + down) / 2
    return (
        cfg.foreground_loss_weight * foreground
        + cfg.affinity_loss_weight * affinity
        + cfg.consistency_loss_weight * consistency
    )


def decode_instances(
    fields: np.ndarray,
    *,
    foreground_threshold: float,
    affinity_threshold: float,
    minimum_instance_size: int,
) -> np.ndarray:
    """Decode an undirected foreground pixel graph into connected instances."""

    fields = np.asarray(fields, dtype=np.float32)
    if fields.ndim != 3 or fields.shape[0] != 3:
        raise ValueError("expected 3 x H x W fields")
    foreground = fields[0] >= foreground_threshold
    result = np.zeros(foreground.shape, np.int32)
    coords = np.argwhere(foreground)
    if not len(coords):
        return result
    index = np.full(foreground.shape, -1, np.int32)
    index[foreground] = np.arange(len(coords), dtype=np.int32)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    right_mask = foreground[:, :-1] & foreground[:, 1:] & (fields[1, :, :-1] >= affinity_threshold)
    if right_mask.any():
        left = index[:, :-1][right_mask]
        right = index[:, 1:][right_mask]
        rows.extend((left, right))
        cols.extend((right, left))
    down_mask = foreground[:-1, :] & foreground[1:, :] & (fields[2, :-1, :] >= affinity_threshold)
    if down_mask.any():
        upper = index[:-1, :][down_mask]
        lower = index[1:, :][down_mask]
        rows.extend((upper, lower))
        cols.extend((lower, upper))
    if rows:
        row = np.concatenate(rows)
        col = np.concatenate(cols)
        graph = sparse.coo_matrix(
            (np.ones(len(row), np.uint8), (row, col)), shape=(len(coords), len(coords))
        ).tocsr()
    else:
        graph = sparse.csr_matrix((len(coords), len(coords)), dtype=np.uint8)
    _, components = csgraph.connected_components(graph, directed=False, return_labels=True)
    counts = np.bincount(components)
    kept = [component for component, count in enumerate(counts) if count >= minimum_instance_size]
    remap = {component: label for label, component in enumerate(kept, 1)}
    for (y, x), component in zip(coords, components, strict=True):
        result[y, x] = remap.get(int(component), 0)
    return result


def assert_resume_compatible(
    stored: Mapping,
    *,
    config: CandidateConfig,
    dataset_sha256: str,
    base_hashes: Sequence[str],
) -> None:
    expected = {
        "config": config.to_contract(),
        "dataset_sha256": dataset_sha256,
        "base_hashes": list(base_hashes),
    }
    if {key: stored.get(key) for key in expected} != expected:
        raise RuntimeError("checkpoint trajectory contract differs from requested run")
    history = stored.get("history")
    if history is None:
        return
    epoch = stored.get("epoch")
    if not isinstance(epoch, int) or epoch < 0 or epoch >= config.epochs or len(history) != epoch + 1:
        raise RuntimeError("checkpoint epoch/history continuity is invalid")
    losses = []
    for expected_epoch, row in enumerate(history):
        if row.get("epoch") != expected_epoch:
            raise RuntimeError("checkpoint epoch/history continuity is invalid")
        value = float(row["validation_loss"])
        if not np.isfinite(value):
            raise RuntimeError("checkpoint history contains a non-finite loss")
        losses.append(value)
    if stored.get("best_epoch") != min(range(len(losses)), key=lambda item: (losses[item], item)):
        raise RuntimeError("checkpoint best epoch differs from the first validation minimum")
