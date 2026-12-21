from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from fslab.learning.constraint_distill import FEATURE_NAMES, _features, _morph_affinity
from research.frontier.morph_affinity.selector import consensus_repair
from research.frontier.pareto_router.features import FEATURE_NAMES as FROZEN_FEATURE_NAMES
from research.frontier.pareto_router.features import extract_features


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/constraint-distill-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_release_assets_are_complete_and_content_addressed() -> None:
    manifest = json.loads((MODEL / "asset-manifest.json").read_text())
    assert manifest["method_id"] == "N9"
    assert manifest["asset_count"] == 6
    assert manifest["asset_bytes"] == sum(row["bytes"] for row in manifest["assets"])
    for row in manifest["assets"]:
        path = MODEL / row["path"]
        assert path.stat().st_size == row["bytes"]
        assert _sha256(path) == row["sha256"]


def test_production_features_and_repair_match_frozen_research_contract() -> None:
    rng = np.random.default_rng(20270109)
    image = rng.random((32, 32), dtype=np.float32)
    arms = {
        name: rng.integers(0, 9, size=(32, 32), dtype=np.int32)
        for name in ("n1", "cellpose_sam", "morph_affinity")
    }
    assert FEATURE_NAMES == FROZEN_FEATURE_NAMES
    np.testing.assert_allclose(_features(image, arms), extract_features(image, arms), atol=0, rtol=0)
    expected = consensus_repair(
        arms["n1"], arms["cellpose_sam"], containment_threshold=0.9
    )[0]
    np.testing.assert_array_equal(_morph_affinity(arms["n1"], arms["cellpose_sam"]), expected)


def test_product_evidence_covers_test_and_canonical_surfaces() -> None:
    run = json.loads((MODEL / "run.json").read_text())
    benchmark = json.loads(
        (ROOT / "data/derived/learned/constraint-distill-v1/benchmark.json").read_text()
    )
    confirmation = json.loads(
        (ROOT / "research/frontier/constraint_distill/CONFIRMATION_RESULT.json").read_text()
    )
    assert confirmation["passed"] is True
    assert run["method"] == "constraint_distill"
    assert run["evaluation"]["n"] == 64
    assert len(run["evaluation"]["cases"]) == 64
    assert len(run["selection_decisions"]) == 64
    assert run["evaluation"]["mean_ap"] > 0.50
    assert benchmark["n_cases"] == 13
    assert len(benchmark["cases"]) == 13
    assert len(benchmark["selection_decisions"]) == 13
