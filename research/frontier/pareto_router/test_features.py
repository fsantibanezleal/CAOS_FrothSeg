from __future__ import annotations

import inspect

import numpy as np
import pytest

from .features import (
    ARM_NAMES,
    FEATURE_NAMES,
    FORBIDDEN_FEATURE_TERMS,
    extract_features,
)


def _mask(offset: int = 0) -> np.ndarray:
    mask = np.zeros((12, 12), dtype=np.int32)
    mask[2 + offset : 6 + offset, 2:6] = 1
    mask[7:10, 7:10] = 2
    return mask


def test_adversarial_truth_identity_and_generator_metadata_cannot_enter_feature_api() -> None:
    parameters = tuple(inspect.signature(extract_features).parameters)
    assert parameters == ("image", "predictions")
    assert not any(
        forbidden in name for forbidden in FORBIDDEN_FEATURE_TERMS for name in FEATURE_NAMES
    )
    image = np.arange(144, dtype=np.float64).reshape(12, 12)
    predictions = {name: _mask(index % 2) for index, name in enumerate(ARM_NAMES)}
    first = extract_features(image, predictions)
    second = extract_features(image.copy(), {name: value.copy() for name, value in predictions.items()})
    assert np.array_equal(first, second)
    assert first.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(first).all()


def test_adversarial_feature_extraction_retains_failure_state_without_nonfinite_values() -> None:
    image = np.ones((12, 12), dtype=np.float64)
    predictions = {
        "n1": _mask(),
        "cellpose_sam": RuntimeError("frozen inference failed"),
        "morph_affinity": _mask(1),
    }
    vector = extract_features(image, predictions)
    failure_index = FEATURE_NAMES.index("cellpose_sam_failure")
    assert vector[failure_index] == 1.0
    assert np.isfinite(vector).all()


def test_adversarial_malformed_arm_set_is_refused() -> None:
    with pytest.raises(ValueError, match="exactly"):
        extract_features(np.ones((4, 4)), {"n1": np.ones((4, 4), dtype=np.int32)})
