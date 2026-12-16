from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage import draw

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from research.frontier.radial_lamella.radial import (  # noqa: E402
    _ray_distance,
    build_model,
    decode_instances,
    radial_targets,
)


def _two_disks() -> np.ndarray:
    labels = np.zeros((64, 64), dtype=np.int32)
    rr, cc = draw.disk((20, 19), 10, shape=labels.shape)
    labels[rr, cc] = 1
    rr, cc = draw.disk((43, 45), 12, shape=labels.shape)
    labels[rr, cc] = 2
    return labels


def _reference_targets(labels: np.ndarray, *, n_rays: int, max_radius: float) -> np.ndarray:
    """Small, deliberately slow reference for target-builder parity."""
    foreground = labels > 0
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    boundary = ndi.binary_dilation(boundary, iterations=1) & foreground
    center = np.zeros(labels.shape, dtype=np.float32)
    rays = np.zeros((n_rays, *labels.shape), dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    for instance_id in np.unique(labels)[1:]:
        instance = labels == instance_id
        distance = ndi.distance_transform_edt(instance)
        cy, cx = np.unravel_index(int(np.argmax(distance)), distance.shape)
        impulse = np.zeros(labels.shape, dtype=np.float32)
        impulse[cy, cx] = 1.0
        heat = ndi.gaussian_filter(impulse, sigma=1.25)
        heat /= heat.max()
        heat *= instance
        center = np.maximum(center, heat)
        center_rays = np.asarray(
            [_ray_distance(labels, int(instance_id), cy, cx, angle, max_radius) / max_radius for angle in angles],
            dtype=np.float32,
        )
        ys, xs = np.nonzero((heat >= 0.05) & instance)
        rays[:, ys, xs] = center_rays[:, None]
    return np.concatenate((foreground[None], boundary[None], center[None], rays)).astype(np.float32)


def test_radial_targets_are_bounded_and_supervise_each_instance() -> None:
    labels = _two_disks()
    target = radial_targets(labels, n_rays=16, max_radius=32)

    assert target.shape == (19, 64, 64)
    assert np.all((target >= 0.0) & (target <= 1.0))
    assert np.count_nonzero(target[2] == 1.0) == 2
    assert np.count_nonzero(target[3:]) > 0
    assert np.all(target[0] == (labels > 0))


def test_optimised_targets_match_full_image_reference_including_edges() -> None:
    labels = _two_disks()
    labels[:6, :8] = 3
    expected = _reference_targets(labels, n_rays=16, max_radius=32)

    actual = radial_targets(labels, n_rays=16, max_radius=32)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-7)


def test_oracle_radial_target_decodes_two_nonoverlapping_instances() -> None:
    target = radial_targets(_two_disks(), n_rays=32, max_radius=32)
    decoded = decode_instances(
        target,
        foreground_threshold=0.5,
        boundary_threshold=0.65,
        center_threshold=0.15,
        min_distance=3,
        nms_threshold=0.5,
        max_radius=32,
    )

    assert decoded.max() == 2
    assert decoded[20, 19] > 0
    assert decoded[43, 45] > 0
    assert decoded[20, 19] != decoded[43, 45]
    assert np.count_nonzero(decoded) > 0.75 * np.count_nonzero(_two_disks())


def test_radial_model_preserves_lamellastar_shape_and_emits_requested_rays() -> None:
    import torch

    model = build_model(base_channels=8, n_rays=16)
    output = model(torch.zeros((2, 1, 64, 64), dtype=torch.float32))

    assert output.shape == (2, 19, 64, 64)


def test_radial_model_rejects_invalid_ray_count() -> None:
    import pytest

    with pytest.raises(ValueError, match="multiple of four"):
        build_model(base_channels=8, n_rays=10)


def test_adversarial_invalid_ray_count_is_refused() -> None:
    test_radial_model_rejects_invalid_ray_count()


def test_adversarial_exact_oracle_keeps_instances_distinct() -> None:
    test_oracle_radial_target_decodes_two_nonoverlapping_instances()
