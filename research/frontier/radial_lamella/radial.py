"""RadialLamella architecture, targets, and polygon decoder.

The module is intentionally independent of the accepted method registry.  It reuses the
published LamellaStar encoder topology, replaces its four-channel head with a radial
proposal head, and contains no code that can read a held-out split.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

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


@lru_cache(maxsize=16)
def _gaussian_impulse_bank(length: int, sigma: float) -> np.ndarray:
    """Return every 1D impulse response for an axis of ``length``.

    The bank preserves SciPy's default reflected image-edge behaviour while avoiding a
    full-image Gaussian filter for every instance.  A 2D impulse response is the outer
    product of the corresponding cached row and column responses.
    """
    identity = np.eye(length, dtype=np.float32)
    return ndi.gaussian_filter1d(identity, sigma=sigma, axis=1)


def _center_ray_distances(
    labels: np.ndarray,
    instance_id: int,
    center_y: int,
    center_x: int,
    angles: np.ndarray,
    max_radius: float,
) -> np.ndarray:
    """Vectorised equivalent of ``_ray_distance`` for every proposal ray."""
    steps = np.arange(0.5, max_radius + 0.5, 0.5, dtype=np.float64)
    yy = np.rint(center_y + np.sin(angles)[:, None] * steps[None]).astype(np.int32)
    xx = np.rint(center_x + np.cos(angles)[:, None] * steps[None]).astype(np.int32)
    valid = (yy >= 0) & (yy < labels.shape[0]) & (xx >= 0) & (xx < labels.shape[1])
    inside = np.zeros(valid.shape, dtype=bool)
    inside[valid] = labels[yy[valid], xx[valid]] == instance_id
    prefix_inside = np.logical_and.accumulate(inside, axis=1)
    counts = prefix_inside.sum(axis=1)
    last_indices = np.maximum(counts - 1, 0)
    distances = steps[last_indices]
    distances[counts == 0] = 0.5
    return (distances / max_radius).astype(np.float32)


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

    y_impulses = _gaussian_impulse_bank(labels.shape[0], 1.25)
    x_impulses = _gaussian_impulse_bank(labels.shape[1], 1.25)

    for instance_id in np.unique(labels):
        if instance_id <= 0:
            continue
        instance = labels == instance_id
        instance_y, instance_x = np.nonzero(instance)
        y0 = max(int(instance_y.min()) - 1, 0)
        y1 = min(int(instance_y.max()) + 2, labels.shape[0])
        x0 = max(int(instance_x.min()) - 1, 0)
        x1 = min(int(instance_x.max()) + 2, labels.shape[1])
        local_distance = ndi.distance_transform_edt(instance[y0:y1, x0:x1])
        local_y, local_x = np.unravel_index(int(np.argmax(local_distance)), local_distance.shape)
        cy, cx = y0 + int(local_y), x0 + int(local_x)

        y_profile = y_impulses[cy]
        x_profile = x_impulses[cx]
        heat_y = np.flatnonzero(y_profile)
        heat_x = np.flatnonzero(x_profile)
        heat = y_profile[heat_y, None] * x_profile[None, heat_x]
        heat /= float(heat.max())
        instance_support = instance[np.ix_(heat_y, heat_x)]
        center_y, center_x = np.nonzero(instance_support)
        center_ys = heat_y[center_y]
        center_xs = heat_x[center_x]
        center[center_ys, center_xs] = np.maximum(
            center[center_ys, center_xs],
            heat[center_y, center_x],
        )
        support = (heat >= 0.05) & instance_support
        support_y, support_x = np.nonzero(support)
        ys = heat_y[support_y]
        xs = heat_x[support_x]
        # The proposal is anchored at the most interior point. Repeating that centre's
        # polygon over the small Gaussian support supplies a learnable loss region without
        # pretending that off-centre pixels describe a second polygon and avoids an
        # O(instances * support * rays * radius) target builder.
        center_rays = _center_ray_distances(
            labels,
            int(instance_id),
            int(cy),
            int(cx),
            angles,
            max_radius,
        )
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
