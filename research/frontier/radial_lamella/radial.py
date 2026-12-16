"""RadialLamella architecture, targets, and polygon decoder.

The module is intentionally independent of the accepted method registry.  It reuses the
published LamellaStar encoder topology, replaces its four-channel head with a radial
proposal head, and contains no code that can read a held-out split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import draw, feature

DEFAULT_N_RAYS = 32
DEFAULT_MAX_RADIUS = 96.0


def build_model(*, base_channels: int = 24, n_rays: int = DEFAULT_N_RAYS):
    """Build the N1 gated encoder with an N2 radial proposal head."""
    from fslab.learning.multitask_models import build_model as build_multitask_model
    from torch import nn

    if n_rays < 8 or n_rays % 4:
        raise ValueError("n_rays must be a multiple of four and at least eight")
    model = build_multitask_model("lamellastar", base_channels)
    # foreground, boundary, center objectness, then n_rays normalized distances
    model.head = nn.Conv2d(base_channels, 3 + n_rays, 1)
    return model


def _boundary(labels: np.ndarray) -> np.ndarray:
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    return ndi.binary_dilation(boundary, iterations=1) & (labels > 0)


def _ray_distance(
    labels: np.ndarray,
    instance_id: int,
    y: int,
    x: int,
    angle: float,
    max_radius: float,
) -> float:
    """Trace one sub-pixel ray until it exits its instance."""
    height, width = labels.shape
    sin_a, cos_a = np.sin(angle), np.cos(angle)
    previous = 0.0
    # Half-pixel steps avoid the strong angular quantisation of integer-only rays.
    for distance in np.arange(0.5, max_radius + 0.5, 0.5):
        yy = int(round(y + sin_a * distance))
        xx = int(round(x + cos_a * distance))
        if yy < 0 or yy >= height or xx < 0 or xx >= width:
            break
        if int(labels[yy, xx]) != instance_id:
            break
        previous = float(distance)
    return max(previous, 0.5)


def radial_targets(
    labels: np.ndarray,
    *,
    n_rays: int = DEFAULT_N_RAYS,
    max_radius: float = DEFAULT_MAX_RADIUS,
) -> np.ndarray:
    """Create foreground, boundary, center, and radial-distance targets.

    Radial regression is supervised in a compact neighbourhood around the most interior
    point of every instance. This preserves the polygon-proposal mechanism without
    pretending that an arbitrary lamella pixel is a reliable object centre.
    """
    labels = np.asarray(labels, dtype=np.int32)
    if labels.ndim != 2:
        raise ValueError("labels must be a 2D instance-id image")
    if n_rays < 8 or n_rays % 4:
        raise ValueError("n_rays must be a multiple of four and at least eight")
    foreground = labels > 0
    boundary = _boundary(labels)
    center = np.zeros(labels.shape, dtype=np.float32)
    rays = np.zeros((n_rays, *labels.shape), dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)

    for instance_id in np.unique(labels):
        if instance_id <= 0:
            continue
        instance = labels == instance_id
        distance = ndi.distance_transform_edt(instance)
        cy, cx = np.unravel_index(int(np.argmax(distance)), distance.shape)
        impulse = np.zeros(labels.shape, dtype=np.float32)
        impulse[cy, cx] = 1.0
        heat = ndi.gaussian_filter(impulse, sigma=1.25)
        if heat.max() > 0:
            heat /= heat.max()
        heat *= instance
        center = np.maximum(center, heat)
        # The proposal is anchored at the most interior point. Repeating that centre's
        # polygon over the small Gaussian support supplies a learnable loss region without
        # pretending that off-centre pixels describe a second polygon and avoids an
        # O(instances * support * rays * radius) target builder.
        center_rays = np.asarray(
            [
                _ray_distance(
                    labels,
                    int(instance_id),
                    int(cy),
                    int(cx),
                    float(angle),
                    max_radius,
                )
                / max_radius
                for angle in angles
            ],
            dtype=np.float32,
        )
        ys, xs = np.nonzero((heat >= 0.05) & instance)
        rays[:, ys, xs] = center_rays[:, None]

    return np.concatenate(
        (
            foreground.astype(np.float32)[None],
            boundary.astype(np.float32)[None],
            center[None],
            rays,
        ),
        axis=0,
    )


@dataclass(frozen=True)
class Candidate:
    score: float
    mask: np.ndarray
    center_y: int
    center_x: int


def _mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection = int(np.count_nonzero(left & right))
    if intersection == 0:
        return 0.0
    union = int(np.count_nonzero(left | right))
    return intersection / max(union, 1)


def decode_instances(
    probabilities: np.ndarray,
    *,
    foreground_threshold: float = 0.5,
    boundary_threshold: float = 0.65,
    center_threshold: float = 0.15,
    min_distance: int = 3,
    nms_threshold: float = 0.5,
    max_radius: float = DEFAULT_MAX_RADIUS,
) -> np.ndarray:
    """Decode radial proposals with mask-IoU non-maximum suppression."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 3 or probabilities.shape[0] < 11:
        raise ValueError("probabilities must be (3+n_rays, height, width)")
    foreground = probabilities[0] >= foreground_threshold
    boundary = probabilities[1]
    center_surface = probabilities[2] * (1.0 - boundary)
    center_surface[~foreground] = 0.0
    center_surface[boundary >= boundary_threshold] = 0.0
    coords = feature.peak_local_max(
        center_surface,
        threshold_abs=center_threshold,
        min_distance=min_distance,
        labels=foreground,
        exclude_border=False,
    )
    height, width = foreground.shape
    ray_count = probabilities.shape[0] - 3
    angles = np.linspace(0.0, 2.0 * np.pi, ray_count, endpoint=False)
    candidates: list[Candidate] = []
    for y, x in coords:
        distances = np.clip(probabilities[3:, y, x], 0.5 / max_radius, 1.0) * max_radius
        vertices_y = y + np.sin(angles) * distances
        vertices_x = x + np.cos(angles) * distances
        rr, cc = draw.polygon(vertices_y, vertices_x, shape=(height, width))
        mask = np.zeros((height, width), dtype=bool)
        mask[rr, cc] = True
        mask &= foreground
        if not np.any(mask):
            continue
        score = float(center_surface[y, x] * np.mean(probabilities[0][mask]))
        candidates.append(Candidate(score, mask, int(y), int(x)))

    accepted: list[Candidate] = []
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        if any(_mask_iou(candidate.mask, kept.mask) > nms_threshold for kept in accepted):
            continue
        accepted.append(candidate)

    labels = np.zeros((height, width), dtype=np.int32)
    # Highest-confidence proposal owns overlap pixels.
    for instance_id, candidate in enumerate(accepted, start=1):
        labels[candidate.mask & (labels == 0)] = instance_id
    return labels
