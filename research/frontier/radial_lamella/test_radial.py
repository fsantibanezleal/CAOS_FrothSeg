from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from skimage import draw

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from research.frontier.radial_lamella.radial import (  # noqa: E402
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


def test_radial_targets_are_bounded_and_supervise_each_instance() -> None:
    labels = _two_disks()
    target = radial_targets(labels, n_rays=16, max_radius=32)

    assert target.shape == (19, 64, 64)
    assert np.all((target >= 0.0) & (target <= 1.0))
    assert np.count_nonzero(target[2] == 1.0) == 2
    assert np.count_nonzero(target[3:]) > 0
    assert np.all(target[0] == (labels > 0))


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
