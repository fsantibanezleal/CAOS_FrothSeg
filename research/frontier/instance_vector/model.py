"""Frozen InstanceVector representation, network, objective, and decoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, segmentation

SEEDS = (20261220, 20261221, 20261222)
CALIBRATION_GRID = {
    "foreground_threshold": (0.5, 0.6),
    "center_threshold": (0.10, 0.15, 0.20),
    "boundary_magnitude": (0.10, 0.20),
    "min_center_distance": (2, 3),
    "gradient_threshold": (0.20, 0.30),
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
    displacement_loss_weight: float = 4.0
    signed_boundary_loss_weight: float = 2.0
    center_loss_weight: float = 2.0
    gradient_loss_weight: float = 1.0
    displacement_scale_px: float = 96.0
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
            "displacement_loss_weight": 4.0,
            "signed_boundary_loss_weight": 2.0,
            "center_loss_weight": 2.0,
            "gradient_loss_weight": 1.0,
            "displacement_scale_px": 96.0,
            "epoch_order": "default_rng(seed + epoch)",
        }
        if self.seed not in SEEDS or any(getattr(self, key) != value for key, value in expected.items()):
            raise ValueError("InstanceVector configuration differs from the preregistered trajectory")

    def to_contract(self) -> dict:
        return {
            **asdict(self),
            "calibration_grid": {name: list(values) for name, values in CALIBRATION_GRID.items()},
            "checkpoint_selection": "minimum composite validation loss; first epoch wins ties",
        }


def build_model():
    """Construct the frozen three-level residual encoder-decoder."""

    from torch import nn
    import torch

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

    class InstanceVectorNet(nn.Module):
        def __init__(self):
            super().__init__()
            widths = (32, 64, 128)
            self.stem = nn.Sequential(
                nn.Conv2d(5, widths[0], 3, padding=1, bias=False), nn.BatchNorm2d(widths[0]), nn.SiLU()
            )
            self.enc1 = ResidualBlock(widths[0])
            self.down1 = nn.Conv2d(widths[0], widths[1], 3, stride=2, padding=1)
            self.enc2 = ResidualBlock(widths[1])
            self.down2 = nn.Conv2d(widths[1], widths[2], 3, stride=2, padding=1)
            self.bottleneck = ResidualBlock(widths[2])
            self.up2 = nn.ConvTranspose2d(widths[2], widths[1], 2, stride=2)
            self.dec2 = nn.Sequential(nn.Conv2d(widths[1] * 2, widths[1], 3, padding=1), nn.SiLU(), ResidualBlock(widths[1]))
            self.up1 = nn.ConvTranspose2d(widths[1], widths[0], 2, stride=2)
            self.dec1 = nn.Sequential(nn.Conv2d(widths[0] * 2, widths[0], 3, padding=1), nn.SiLU(), ResidualBlock(widths[0]))
            self.head = nn.Conv2d(widths[0], 5, 1)

        def forward(self, tensor):
            one = self.enc1(self.stem(tensor))
            two = self.enc2(self.down1(one))
            center = self.bottleneck(self.down2(two))
            up_two = self.up2(center)
            if up_two.shape[-2:] != two.shape[-2:]:
                up_two = torch.nn.functional.interpolate(up_two, size=two.shape[-2:], mode="bilinear", align_corners=False)
            two_out = self.dec2(torch.cat((up_two, two), 1))
            up_one = self.up1(two_out)
            if up_one.shape[-2:] != one.shape[-2:]:
                up_one = torch.nn.functional.interpolate(up_one, size=one.shape[-2:], mode="bilinear", align_corners=False)
            return self.head(self.dec1(torch.cat((up_one, one), 1)))

    return InstanceVectorNet()


def training_targets(labels: np.ndarray, *, displacement_scale_px: float = 96.0) -> np.ndarray:
    """Return foreground, horizontal, vertical, signed-distance, and centre targets."""

    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be one integer H x W instance map")
    foreground = labels > 0
    horizontal = np.zeros(labels.shape, np.float32)
    vertical = np.zeros(labels.shape, np.float32)
    centre = np.zeros(labels.shape, np.float32)
    y_grid, x_grid = np.indices(labels.shape)
    for instance_id in np.unique(labels):
        if instance_id == 0:
            continue
        mask = labels == instance_id
        ys, xs = np.nonzero(mask)
        cy, cx = float(ys.mean()), float(xs.mean())
        horizontal[mask] = np.clip((cx - x_grid[mask]) / displacement_scale_px, -1.0, 1.0)
        vertical[mask] = np.clip((cy - y_grid[mask]) / displacement_scale_px, -1.0, 1.0)
        centre[int(round(cy)), int(round(cx))] = 1.0
    centre = ndi.gaussian_filter(centre, 1.25)
    if centre.max() > 0:
        centre /= centre.max()
    inside = ndi.distance_transform_edt(foreground)
    outside = ndi.distance_transform_edt(~foreground)
    signed = inside - outside
    signed /= max(float(np.percentile(np.abs(signed), 99)), 1.0)
    signed = np.clip(signed, -1.0, 1.0).astype(np.float32)
    return np.stack((foreground.astype(np.float32), horizontal, vertical, signed, centre)).astype(np.float32)


def prediction_fields(logits):
    """Map raw network channels to the frozen field domains."""

    import torch

    if logits.ndim != 4 or logits.shape[1] != 5:
        raise ValueError("expected N x 5 logits")
    return torch.cat(
        (
            torch.sigmoid(logits[:, 0:1]),
            torch.tanh(logits[:, 1:4]),
            torch.sigmoid(logits[:, 4:5]),
        ),
        dim=1,
    )


def _gradient(tensor):
    dx = tensor[..., :, 1:] - tensor[..., :, :-1]
    dy = tensor[..., 1:, :] - tensor[..., :-1, :]
    return dx, dy


def candidate_loss(logits, truth, *, config: CandidateConfig | None = None):
    """Composite preregistered objective, including displacement-gradient consistency."""

    import torch
    from torch.nn import functional as functional

    if logits.shape != truth.shape or logits.ndim != 4 or logits.shape[1] != 5:
        raise ValueError("expected identical N x 5 logits and targets")
    cfg = config or CandidateConfig(SEEDS[0])
    fields = prediction_fields(logits)
    foreground = functional.binary_cross_entropy_with_logits(logits[:, 0], truth[:, 0])
    mask = truth[:, 0:1]
    displacement = functional.smooth_l1_loss(fields[:, 1:3] * mask, truth[:, 1:3] * mask)
    signed = functional.smooth_l1_loss(fields[:, 3], truth[:, 3])
    centre = functional.binary_cross_entropy_with_logits(logits[:, 4], truth[:, 4])
    gradient = torch.zeros((), dtype=logits.dtype, device=logits.device)
    for channel in (1, 2):
        predicted_dx, predicted_dy = _gradient(fields[:, channel])
        truth_dx, truth_dy = _gradient(truth[:, channel])
        gradient = gradient + functional.smooth_l1_loss(predicted_dx, truth_dx)
        gradient = gradient + functional.smooth_l1_loss(predicted_dy, truth_dy)
    return (
        cfg.foreground_loss_weight * foreground
        + cfg.displacement_loss_weight * displacement
        + cfg.signed_boundary_loss_weight * signed
        + cfg.center_loss_weight * centre
        + cfg.gradient_loss_weight * gradient
    )


def decode_instances(
    fields: np.ndarray,
    *,
    foreground_threshold: float,
    center_threshold: float,
    boundary_magnitude: float,
    min_center_distance: int,
    gradient_threshold: float,
    minimum_instance_size: int,
) -> np.ndarray:
    """Decode ownership fields through convergence markers and a watershed."""

    fields = np.asarray(fields, dtype=np.float32)
    if fields.shape[0] != 5 or fields.ndim != 3:
        raise ValueError("expected 5 x H x W fields")
    foreground = fields[0] >= foreground_threshold
    if not foreground.any():
        return np.zeros(foreground.shape, np.int32)
    horizontal, vertical, signed, centre = fields[1], fields[2], fields[3], fields[4]
    dh_dx = np.abs(np.gradient(horizontal, axis=1))
    dv_dy = np.abs(np.gradient(vertical, axis=0))
    ownership_edge = np.maximum(dh_dx, dv_dy)
    interior = foreground & (signed >= boundary_magnitude) & (ownership_edge <= gradient_threshold)
    marker_surface = centre + 0.5 * np.clip(signed, 0.0, 1.0)
    marker_surface[~interior] = 0.0
    coordinates = feature.peak_local_max(
        marker_surface,
        min_distance=min_center_distance,
        threshold_abs=center_threshold,
        labels=interior,
        exclude_border=False,
    )
    markers = np.zeros(foreground.shape, np.int32)
    for marker_id, (y, x) in enumerate(coordinates, 1):
        markers[y, x] = marker_id
    if not markers.max():
        markers, _ = ndi.label(interior)
    if not markers.max():
        return markers.astype(np.int32)
    surface = ownership_edge - np.clip(signed, -1.0, 1.0)
    result = segmentation.watershed(surface, markers=markers, mask=foreground, watershed_line=True).astype(np.int32)
    counts = np.bincount(result.ravel())
    for instance_id in np.flatnonzero(counts < minimum_instance_size):
        if instance_id:
            result[result == instance_id] = 0
    result, _ = ndi.label(result > 0) if result.max() == 1 else (result, int(result.max()))
    return result.astype(np.int32)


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
    if stored.get("best_epoch") != min(range(len(losses)), key=lambda index: (losses[index], index)):
        raise RuntimeError("checkpoint best epoch differs from the first validation minimum")
