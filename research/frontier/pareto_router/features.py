"""Truth-free image and prediction features for ParetoRouter.

The public API intentionally accepts only image pixels and frozen-arm predictions. Sample,
group, condition, generator, truth, and protected-surface metadata cannot enter inference.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping

import numpy as np

ARM_NAMES = ("n1", "cellpose_sam", "morph_affinity")
IMAGE_FEATURE_NAMES = (
    "image_mean",
    "image_std",
    "image_q10",
    "image_q50",
    "image_q90",
    "image_dark_fraction",
    "image_glare_fraction",
    "image_gradient_mean",
    "image_gradient_std",
    "image_laplacian_variance",
    "image_entropy",
)
ARM_FEATURE_SUFFIXES = (
    "failure",
    "count",
    "foreground_fraction",
    "d10",
    "d50",
    "d90",
    "d32",
    "diameter_cv",
    "boundary_gradient_support",
)
PAIR_FEATURE_SUFFIXES = (
    "count_relative_difference",
    "d32_relative_difference",
    "foreground_iou",
    "boundary_iou",
)
PAIR_NAMES = tuple(f"{left}__{right}" for left, right in itertools.combinations(ARM_NAMES, 2))
FEATURE_NAMES = (
    *IMAGE_FEATURE_NAMES,
    *(f"{arm}_{suffix}" for arm in ARM_NAMES for suffix in ARM_FEATURE_SUFFIXES),
    *(f"{pair}_{suffix}" for pair in PAIR_NAMES for suffix in PAIR_FEATURE_SUFFIXES),
)
FORBIDDEN_FEATURE_TERMS = (
    "truth",
    "label",
    "sample_id",
    "group_id",
    "condition",
    "seed",
    "spec",
    "generation",
)


def _image(value: np.ndarray) -> np.ndarray:
    image = np.asarray(value, np.float64)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("image must be a finite two-dimensional array")
    if image.size == 0:
        raise ValueError("image must not be empty")
    lower, upper = float(np.min(image)), float(np.max(image))
    if upper > lower:
        image = (image - lower) / (upper - lower)
    else:
        image = np.zeros_like(image)
    return image


def _labels(value: np.ndarray) -> np.ndarray:
    labels = np.asarray(value)
    if (
        labels.ndim != 2
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any(labels < 0)
    ):
        raise ValueError("prediction must be a two-dimensional nonnegative integer array")
    return labels.astype(np.int32, copy=False)


def _boundaries(labels: np.ndarray) -> np.ndarray:
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[:, :-1] |= labels[:, 1:] != labels[:, :-1]
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    boundary[:-1, :] |= labels[1:, :] != labels[:-1, :]
    return boundary & (labels > 0)


def _diameters(labels: np.ndarray) -> np.ndarray:
    values, counts = np.unique(labels[labels > 0], return_counts=True)
    if not values.size:
        return np.empty(0, dtype=np.float64)
    return 2.0 * np.sqrt(counts.astype(np.float64) / np.pi)


def _d32(diameters: np.ndarray) -> float:
    if not diameters.size:
        return 0.0
    denominator = float(np.sum(diameters**2))
    return float(np.sum(diameters**3) / denominator) if denominator else 0.0


def _relative(left: float, right: float) -> float:
    denominator = max(abs(left), abs(right), 1e-9)
    return abs(left - right) / denominator


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    union = int(np.count_nonzero(left | right))
    return float(np.count_nonzero(left & right) / union) if union else 1.0


def _entropy(image: np.ndarray) -> float:
    counts, _ = np.histogram(image, bins=32, range=(0.0, 1.0))
    probabilities = counts[counts > 0].astype(np.float64) / image.size
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _image_features(image: np.ndarray) -> tuple[float, ...]:
    gy, gx = np.gradient(image)
    gradient = np.hypot(gx, gy)
    laplacian = (
        -4.0 * image
        + np.roll(image, 1, axis=0)
        + np.roll(image, -1, axis=0)
        + np.roll(image, 1, axis=1)
        + np.roll(image, -1, axis=1)
    )
    q10, q50, q90 = np.quantile(image, (0.1, 0.5, 0.9))
    return (
        float(np.mean(image)),
        float(np.std(image)),
        float(q10),
        float(q50),
        float(q90),
        float(np.mean(image <= 0.1)),
        float(np.mean(image >= 0.95)),
        float(np.mean(gradient)),
        float(np.std(gradient)),
        float(np.var(laplacian)),
        _entropy(image),
    )


def _arm_features(
    prediction: np.ndarray | BaseException,
    gradient: np.ndarray,
) -> tuple[tuple[float, ...], np.ndarray | None, np.ndarray | None, float, float]:
    if isinstance(prediction, BaseException):
        return (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), None, None, 0.0, 0.0
    try:
        labels = _labels(prediction)
        diameters = _diameters(labels)
        foreground = labels > 0
        boundary = _boundaries(labels)
        count = float(len(diameters))
        d10, d50, d90 = (
            np.quantile(diameters, (0.1, 0.5, 0.9)) if diameters.size else (0.0, 0.0, 0.0)
        )
        mean = float(np.mean(diameters)) if diameters.size else 0.0
        cv = float(np.std(diameters) / mean) if mean else 0.0
        support = float(np.mean(gradient[boundary])) if np.any(boundary) else 0.0
        d32 = _d32(diameters)
        return (
            0.0,
            count,
            float(np.mean(foreground)),
            float(d10),
            float(d50),
            float(d90),
            d32,
            cv,
            support,
        ), foreground, boundary, count, d32
    except (TypeError, ValueError, FloatingPointError):
        return (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), None, None, 0.0, 0.0


def extract_features(
    image: np.ndarray,
    predictions: Mapping[str, np.ndarray | BaseException],
) -> np.ndarray:
    """Return the fixed feature vector without accepting any truth or identity metadata."""

    if set(predictions) != set(ARM_NAMES):
        raise ValueError(f"predictions must contain exactly {ARM_NAMES}")
    normalized = _image(image)
    gy, gx = np.gradient(normalized)
    gradient = np.hypot(gx, gy)
    values = list(_image_features(normalized))
    arm_state = {}
    for arm in ARM_NAMES:
        arm_values, foreground, boundary, count, d32 = _arm_features(predictions[arm], gradient)
        values.extend(arm_values)
        arm_state[arm] = (foreground, boundary, count, d32)
    for left, right in itertools.combinations(ARM_NAMES, 2):
        left_fg, left_boundary, left_count, left_d32 = arm_state[left]
        right_fg, right_boundary, right_count, right_d32 = arm_state[right]
        if left_fg is None or right_fg is None:
            values.extend((1.0, 1.0, 0.0, 0.0))
        else:
            values.extend(
                (
                    _relative(left_count, right_count),
                    _relative(left_d32, right_d32),
                    _iou(left_fg, right_fg),
                    _iou(left_boundary, right_boundary),
                )
            )
    vector = np.asarray(values, np.float64)
    if vector.shape != (len(FEATURE_NAMES),) or not np.isfinite(vector).all():
        raise RuntimeError("truth-free feature contract produced an invalid vector")
    return vector


if any(term in name for term in FORBIDDEN_FEATURE_TERMS for name in FEATURE_NAMES):
    raise RuntimeError("ParetoRouter feature schema contains a forbidden leakage field")
