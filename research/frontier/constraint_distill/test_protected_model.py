from __future__ import annotations

import numpy as np
import pytest

from research.frontier.pareto_router.features import FEATURE_NAMES

from .distiller import DistillerConfig
from .protected_model import _network, select_predictions


def test_adversarial_protected_network_matches_frozen_output_contract() -> None:
    model = _network(len(FEATURE_NAMES), DistillerConfig())
    output = model.__call__(
        __import__("torch").zeros((4, len(FEATURE_NAMES)), dtype=__import__("torch").float32)
    )
    assert tuple(output.shape) == (4, 4)


def test_adversarial_protected_selection_retains_every_case_and_fails_closed() -> None:
    outputs = np.zeros((4, 3, 2), np.float64)
    outputs[:, :, 0] = 2
    selected, decisions = select_predictions(outputs, np.asarray([True, True, False, True]))
    assert selected.tolist() == [2, 2, 0, 2]
    assert decisions[2]["failed_closed"] is True
    with pytest.raises(ValueError, match="shape"):
        select_predictions(outputs[:, :2], np.ones(4, bool))

