from __future__ import annotations

import numpy as np
import pytest

from research.frontier.pareto_router.features import ARM_NAMES

from .distiller import DistillerConfig, choose_arm, constraint_oracle


def _rows() -> dict[str, list[dict]]:
    conditions = [
        "bursting", "coarse-froth", "dark-defocus-compound", "defocus",
        "edge-framing", "fine-froth", "glare-motion-compound", "glare-storm",
        "high-load", "low-light-noise", "microbubble-cloud", "mono-clean",
        "motion-fast", "poly-normal", "watery", "wide-bimodal-proxy",
    ]
    result = {name: [] for name in ARM_NAMES}
    metrics = {
        "n1": (0.50, 0.60, 0.10, 1.0, 10, 2),
        "cellpose_sam": (0.45, 0.55, 0.12, 1.1, 8, 1),
        "morph_affinity": (0.80, 0.80, 0.04, 0.4, 3, 0),
    }
    for index in range(64):
        condition = conditions[index % len(conditions)]
        for name in ARM_NAMES:
            ap, boundary, d32, bsd, merges, splits = metrics[name]
            result[name].append(
                {
                    "sample_id": f"sample-{index}",
                    "group_id": f"group-{index // 2}",
                    "condition_id": condition,
                    "appearance_index": index % 2,
                    "failed": False,
                    "ap": ap,
                    "boundary_fscore": boundary,
                    "d32_relative_error": d32,
                    "bsd_wasserstein": bsd,
                    "merges": merges,
                    "splits": splits,
                }
            )
    return result


def test_adversarial_constraint_oracle_uses_only_training_indices_and_satisfies_fixed_margins() -> None:
    rows = _rows()
    labels = constraint_oracle(np.arange(64), rows)
    assert labels.shape == (64,)
    assert set(labels.tolist()) == {ARM_NAMES.index("morph_affinity")}
    with pytest.raises(ValueError, match="all three arms"):
        constraint_oracle(np.arange(64), {"n1": rows["n1"]})


def test_adversarial_inference_never_accepts_truth_or_metadata_and_fails_closed() -> None:
    outputs = np.asarray([[2, 0.2], [2, 0.3], [2, 0.4]], np.float64)
    selected, evidence = choose_arm(outputs)
    assert selected == ARM_NAMES.index("morph_affinity")
    assert evidence["reason"] == "unanimous-distilled-arm"

    outputs[:, 1] = 0.8
    selected, evidence = choose_arm(outputs)
    assert selected == ARM_NAMES.index("cellpose_sam")
    assert evidence["reason"] == "unanimous-fine-risk-override"

    outputs[2, 0] = 0
    outputs[:, 1] = 0.2
    selected, evidence = choose_arm(outputs)
    assert selected == ARM_NAMES.index("n1")
    assert evidence == {"arm": "n1", "failed_closed": True, "reason": "ensemble-disagreement"}

    selected, evidence = choose_arm(outputs, feature_valid=False)
    assert selected == 0 and evidence["reason"] == "invalid-feature-or-output"
    with pytest.raises(TypeError):
        choose_arm(outputs, truth=np.ones(3))  # type: ignore[call-arg]


def test_adversarial_frozen_configuration_rejects_post_result_tuning() -> None:
    DistillerConfig().validate()
    with pytest.raises(ValueError, match="constraint margins"):
        DistillerConfig(d32_training_factor=1.0).validate()
    with pytest.raises(ValueError, match="architecture"):
        DistillerConfig(hidden_width=128).validate()

