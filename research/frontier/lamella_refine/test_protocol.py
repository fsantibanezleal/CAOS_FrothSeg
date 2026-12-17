from __future__ import annotations

import json
import multiprocessing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from research.frontier.lamella_refine.admission import (
    aggregate_rows,
    build_paired_evaluation,
    confirmation_admission,
    development_admission,
    failure_row,
    mechanism_admission,
)
from research.frontier.lamella_refine.model import (
    CandidateConfig,
    apply_residuals,
    assert_resume_compatible,
    build_model,
    candidate_loss,
    training_targets,
)
from research.frontier.lamella_refine.experiment import (
    load_confirmation_models,
    preflight_cuda,
)
from research.frontier.lamella_refine.protocol import (
    ArtifactSource,
    CONFIRMATION_GROUPS,
    CONFIRMATION_SAMPLES,
    FixtureBindingResolver,
    FixtureCandidateResolver,
    StoragePolicy,
    TestCrypto,
    assert_promotable,
    burn_confirmation,
    confirmation_plan,
    create_and_seal_confirmation,
    guarded_open_confirmation,
    protected_key_sets,
    read_confirmation_state,
    validate_spent_capability,
    verify_sealed_surface,
)


def _fake_materializer(rows, image_size):
    return (
        np.zeros((len(rows), image_size, image_size), dtype=np.uint8),
        np.zeros((len(rows), image_size, image_size), dtype=np.uint16),
    )


def _artifact_source(root: Path, name: str, *, method: str) -> ArtifactSource:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    run = folder / "run.json"
    weight = folder / "weights.bin"
    decoder = folder / "decoder.json"
    settings = folder / "settings.json"
    if not run.exists():
        run.write_text(json.dumps({"method": method}), encoding="utf-8")
    if not weight.exists():
        weight.write_bytes(f"{name}-official-weight".encode())
    if not decoder.exists():
        decoder.write_text(json.dumps({"name": f"{name}-decoder"}), encoding="utf-8")
    if not settings.exists():
        settings.write_text(json.dumps({"mode": "official"}), encoding="utf-8")
    return ArtifactSource(
        run_path=run,
        weight_paths=(weight,),
        decoder_path=decoder,
        settings_path=settings,
    )


def _test_sources(root: Path) -> dict[str, ArtifactSource]:
    return {
        "n1": _artifact_source(root, "n1", method="lamellastar"),
        "cellpose_sam": _artifact_source(root, "cellpose", method="cellpose_sam"),
    }


def _candidate_source(root: Path) -> ArtifactSource:
    return _artifact_source(root, "candidate", method="lamella_refine")


def _fixture(root: Path):
    return (
        StoragePolicy.testing(root),
        FixtureBindingResolver(_test_sources(root)),
        FixtureCandidateResolver(_candidate_source(root)),
        TestCrypto(),
    )


def _seal(root: Path, *, rows=None, crash_at=None):
    policy, resolver, _, crypto = _fixture(root)
    return create_and_seal_confirmation(
        root,
        rows=rows,
        materializer=_fake_materializer,
        binding_resolver=resolver,
        crypto=crypto,
        recipient=crypto.recipient,
        storage_policy=policy,
        crash_at=crash_at,
    )


def _burn(root: Path, *, crash_at=None):
    policy, resolver, candidate, crypto = _fixture(root)
    return burn_confirmation(
        root,
        identity=crypto.identity,
        binding_resolver=resolver,
        candidate_resolver=candidate,
        crypto=crypto,
        storage_policy=policy,
        crash_at=crash_at,
    )


def _race_burn(payload) -> str:
    root, policy, resolver, candidate, crypto = payload
    try:
        burn_confirmation(
            root,
            identity=crypto.identity,
            binding_resolver=resolver,
            candidate_resolver=candidate,
            crypto=crypto,
            storage_policy=policy,
        )
        return "winner"
    except RuntimeError as error:
        return f"refused:{error}"


def _summary(
    ap: float,
    *,
    boundary: float = 0.90,
    d32: float = 0.10,
    bsd: float = 1.0,
    merges: float = 3.0,
    splits: float = 2.0,
) -> dict:
    return {
        "mean_ap": ap,
        "mean_exact_boundary_fscore": boundary,
        "mean_d32_relative_error": d32,
        "mean_bsd_wasserstein": bsd,
        "fine_froth_mean_merges": merges,
        "coarse_froth_mean_splits": splits,
        "condition_mean_ap": {f"c{i:02d}": ap for i in range(16)},
    }


CONDITIONS = ("fine-froth", "coarse-froth", *(f"c{i:02d}" for i in range(14)))


def _arm_rows(
    ap: float, *, groups: int, boundary: float, d32: float, bsd: float, merges: float, splits: float
) -> list[dict]:
    rows = []
    for condition in CONDITIONS:
        for group in range(groups):
            for appearance in (0, 1):
                rows.append(
                    {
                        "sample_id": f"{condition}-g{group:02d}-a{appearance}",
                        "group_id": f"{condition}-g{group:02d}",
                        "condition_id": condition,
                        "appearance_index": appearance,
                        "ap": ap,
                        "boundary_fscore": boundary,
                        "d32_relative_error": d32,
                        "bsd_wasserstein": bsd,
                        "merges": merges,
                        "splits": splits,
                    }
                )
    return rows


def _paired(*, groups: int, candidate: dict, n1: dict, cellpose: dict):
    return build_paired_evaluation(
        {
            "candidate": _arm_rows(groups=groups, **candidate),
            "n1": _arm_rows(groups=groups, **n1),
            "cellpose_sam": _arm_rows(groups=groups, **cellpose),
        },
        comparator_bindings={"n1": {"auth": "n1"}, "cellpose_sam": {"auth": "cp"}},
        groups_per_condition=groups,
        split="validation" if groups == 2 else "confirmation",
    )


GOOD_CANDIDATE = dict(ap=0.62, boundary=0.92, d32=0.08, bsd=0.8, merges=2, splits=1)
GOOD_N1 = dict(ap=0.55, boundary=0.91, d32=0.09, bsd=0.9, merges=4, splits=3)
GOOD_CELLPOSE = dict(ap=0.56, boundary=0.90, d32=0.10, bsd=1.0, merges=5, splits=4)


def test_confirmation_builder_seals_exact_unseen_surface_before_cuda(tmp_path: Path) -> None:
    report = _seal(tmp_path)

    assert report["sample_count"] == CONFIRMATION_SAMPLES == 256
    assert report["group_count"] == CONFIRMATION_GROUPS == 128
    assert report["condition_count"] == 16
    assert report["overlap_proof"]["passed"] is True
    assert set(report["overlap_proof"]["keys"]) == {
        "sample_id",
        "group_id",
        "geometry_seed",
        "appearance_seed",
    }
    assert read_confirmation_state(tmp_path)["state"] == "sealed-unspent"


def test_mechanism_oracle_enforces_every_falsification_clause() -> None:
    verdict = mechanism_admission(
        _summary(0.52, boundary=0.61, merges=60, splits=7),
        _summary(0.558, boundary=0.67, merges=59, splits=6),
    )

    assert verdict["passed"] is True
    assert all(verdict["clauses"].values())


def test_candidate_contract_and_resume_are_frozen() -> None:
    import torch

    config = CandidateConfig(seed=20261216)
    model = build_model(base_channels=config.base_channels)
    base = torch.randn(2, 4, 32, 32)
    image = torch.rand(2, 1, 32, 32)
    residual = model(torch.cat((image, torch.sigmoid(base)), dim=1))
    corrected = apply_residuals(base, residual)
    truth = torch.from_numpy(np.stack([training_targets(np.zeros((32, 32), np.int32))] * 2))

    assert torch.equal(corrected[:, :4], base)
    assert residual.shape == (2, 5, 32, 32)
    assert torch.isfinite(candidate_loss(corrected, truth))
    assert_resume_compatible(
        {"config": config.to_contract(), "dataset_sha256": "a" * 64, "base_hashes": ["b" * 64]},
        config=config,
        dataset_sha256="a" * 64,
        base_hashes=["b" * 64],
    )


def test_development_admission_requires_both_comparators_and_preservation() -> None:
    result = development_admission(
        _paired(groups=2, candidate=GOOD_CANDIDATE, n1=GOOD_N1, cellpose=GOOD_CELLPOSE),
        bootstrap_lower={"n1": 0.04, "cellpose_sam": 0.03},
    )

    assert result["passed"] is True
    assert all(result["clauses"].values())


def test_confirmation_access_is_atomic_single_use(tmp_path: Path) -> None:
    _seal(tmp_path)
    burned = _burn(tmp_path)

    assert burned.state == "spent"
    policy, _, _, crypto = _fixture(tmp_path)
    archive = guarded_open_confirmation(
        tmp_path,
        capability=burned.capability,
        identity=crypto.identity,
        crypto=crypto,
        storage_policy=policy,
    )
    assert archive["images"].shape[0] == CONFIRMATION_SAMPLES
    with pytest.raises(RuntimeError, match="spent"):
        _burn(tmp_path)
    with pytest.raises(RuntimeError, match="consumed"):
        guarded_open_confirmation(
            tmp_path,
            capability=burned.capability,
            identity=crypto.identity,
            crypto=crypto,
            storage_policy=policy,
        )


def test_confirmation_admission_requires_both_intervals_and_preservation() -> None:
    result = confirmation_admission(
        _paired(groups=8, candidate=GOOD_CANDIDATE, n1=GOOD_N1, cellpose=GOOD_CELLPOSE),
        bootstrap_lower={"n1": 0.02, "cellpose_sam": 0.02},
    )

    assert result["passed"] is True
    assert all(result["clauses"].values())


def test_failed_study_cannot_promote_or_reassign_protected_data() -> None:
    with pytest.raises(RuntimeError, match="not admitted"):
        assert_promotable({"passed": False}, reserve_owner="l2")
    with pytest.raises(RuntimeError, match="N2-owned"):
        assert_promotable({"passed": True}, reserve_owner="l2", requested_reserve="l2")


def test_failure_rows_are_identical_finite_and_never_dropped() -> None:
    rows = [
        failure_row(
            sample_id=f"s{index}",
            group_id=f"g{index}",
            condition_id="fine-froth" if index != 1 else "coarse-froth",
            n_gt=7,
            failure_class=kind,
            message="injected",
        )
        for index, kind in enumerate(("exception", "nonfinite", "malformed"))
    ]

    numeric = {
        key: value for key, value in rows[0].items() if isinstance(value, (int, float)) and key != "nGt"
    }
    assert all(np.isfinite(list(numeric.values())))
    assert all({k: row[k] for k in numeric} == numeric for row in rows)
    assert numeric["ap"] == numeric["boundary_fscore"] == 0.0
    assert numeric["merges"] == numeric["splits"] == 7
    assert numeric["bsd_wasserstein"] == pytest.approx(192 * np.sqrt(2))
    summary = aggregate_rows(rows, split="confirmation")
    assert summary["n"] == 3
    assert summary["condition_counts"] == {"coarse-froth": 1, "fine-froth": 2}
    assert summary["failure_count"] == 3


def test_access_order_and_comparator_hashes_are_fail_closed(tmp_path: Path) -> None:
    called: list[str] = []
    policy = StoragePolicy.testing(tmp_path)
    with pytest.raises(RuntimeError, match="seal"):
        preflight_cuda(tmp_path, initializer=lambda: called.append("cuda"), storage_policy=policy)
    assert called == []

    _seal(tmp_path)
    preflight_cuda(tmp_path, initializer=lambda: called.append("cuda"), storage_policy=policy)
    assert called == ["cuda"]
    with pytest.raises(RuntimeError, match="spent"):
        validate_spent_capability(tmp_path, "not-burned")
    with pytest.raises(RuntimeError, match="spent"):
        load_confirmation_models(
            tmp_path, capability="not-burned", loader=lambda: called.append("models"), storage_policy=policy
        )
    assert "models" not in called

    for field in ("run_path", "weight_paths", "decoder_path", "settings_path"):
        surface = tmp_path / f"mutate-{field}"
        _seal(surface)
        comparator_sources = _test_sources(surface)
        source = comparator_sources["n1"]
        target = source.weight_paths[0] if field == "weight_paths" else getattr(source, field)
        with Path(target).open("ab") as stream:
            stream.write(b"mutation")
        with pytest.raises(RuntimeError, match="comparator"):
            _burn(surface)
        assert read_confirmation_state(surface)["state"] == "sealed-unspent"

    with pytest.raises((FileNotFoundError, RuntimeError), match="candidate|missing"):
        _, resolver, _, crypto = _fixture(tmp_path)
        burn_confirmation(
            tmp_path,
            identity=crypto.identity,
            binding_resolver=resolver,
            candidate_resolver=FixtureCandidateResolver(
                ArtifactSource(
                    run_path=tmp_path / "missing-run.json",
                    weight_paths=(tmp_path / "missing-weights.bin",),
                    decoder_path=tmp_path / "missing-decoder.json",
                    settings_path=tmp_path / "missing-settings.json",
                )
            ),
            crypto=crypto,
            storage_policy=policy,
        )


def test_atomic_ledger_crashes_preserve_one_valid_state(tmp_path: Path) -> None:
    pre_seal = tmp_path / "pre-seal"
    with pytest.raises(RuntimeError, match="injected-before-replace"):
        _seal(pre_seal, crash_at="seal_before_replace")
    assert not (pre_seal / "confirmation-g3.seal.json").exists()
    assert not list(pre_seal.glob("*.tmp"))

    post_seal = tmp_path / "post-seal"
    with pytest.raises(RuntimeError, match="injected-after-replace"):
        _seal(post_seal, crash_at="seal_after_replace")
    assert read_confirmation_state(post_seal)["state"] == "sealed-unspent"

    burn_root = tmp_path / "burn"
    _seal(burn_root)
    with pytest.raises(RuntimeError, match="injected-before-replace"):
        _burn(burn_root, crash_at="burn_before_replace")
    assert read_confirmation_state(burn_root)["state"] == "sealed-unspent"

    with pytest.raises(RuntimeError, match="injected-after-replace"):
        _burn(burn_root, crash_at="burn_after_replace")
    assert read_confirmation_state(burn_root)["state"] == "spent"
    with pytest.raises(RuntimeError, match="spent"):
        _burn(burn_root)


def test_adversarial_concurrent_burn_has_exactly_one_winner(tmp_path: Path) -> None:
    _seal(tmp_path)
    policy, resolver, candidate, crypto = _fixture(tmp_path)
    context = multiprocessing.get_context("spawn")
    payload = (tmp_path, policy, resolver, candidate, crypto)
    with context.Pool(2) as pool:
        results = pool.map(_race_burn, [payload, payload])
    assert results.count("winner") == 1
    assert sum(value.startswith("refused:") for value in results) == 1
    assert read_confirmation_state(tmp_path)["state"] == "spent"


def test_adversarial_confirmation_overlap_or_unsealed_archive_is_refused(tmp_path: Path) -> None:
    plan = confirmation_plan()
    plan[0]["appearance_seed"] = 1_000_001
    with pytest.raises(ValueError, match="appearance_seed"):
        _seal(tmp_path, rows=plan)

    orphan = tmp_path / "orphan"
    orphan.mkdir()
    (orphan / "confirmation-g3.npz.age").write_bytes(b"unregistered")
    with pytest.raises(RuntimeError, match="unregistered|incomplete"):
        _seal(orphan)


def test_adversarial_canonical_plan_and_production_binding_cannot_be_substituted(tmp_path: Path) -> None:
    for field in ("geometry_seed", "appearance_seed", "group_id", "condition_id"):
        rows = confirmation_plan()
        rows[0][field] = 9_000_000 if "seed" in field else f"mutated-{field}"
        with pytest.raises(ValueError, match="canonical|overlap|requires"):
            _seal(tmp_path / field, rows=rows)
    for field in ("seed", "appearance_seed"):
        rows = confirmation_plan()
        rows[0]["spec"] = dict(rows[0]["spec"])
        rows[0]["spec"][field] = 9_000_000
        with pytest.raises(ValueError, match="canonical"):
            _seal(tmp_path / f"spec-{field}", rows=rows)

    policy = StoragePolicy.testing(tmp_path / "fake-binding")
    crypto = TestCrypto()
    with pytest.raises(RuntimeError, match="canonical comparator resolver"):
        create_and_seal_confirmation(
            tmp_path / "fake-binding",
            materializer=_fake_materializer,
            binding_resolver=lambda: {
                "n1": {"method": "lamellastar"},
                "cellpose_sam": {"method": "cellpose_sam"},
            },
            crypto=crypto,
            recipient=crypto.recipient,
            storage_policy=policy,
        )


def test_adversarial_production_storage_rejects_non_e_and_wrong_output() -> None:
    with pytest.raises(RuntimeError, match="E:"):
        StoragePolicy(Path("D:/training"), Path("D:/temp")).validate_output(
            Path("D:/training/n3-lamella-refine")
        )
    with pytest.raises(RuntimeError, match="exactly"):
        StoragePolicy(Path("E:/_Training/CAOS_FrothSeg"), Path("E:/_Temp/FrothSeg")).validate_output(
            Path("E:/_Training/CAOS_FrothSeg/other")
        )


def test_adversarial_appearance_seed_overlap_is_refused(tmp_path: Path) -> None:
    protected = protected_key_sets()
    for generation in ("working", "reserve_g1", "reserve_g2"):
        rows = confirmation_plan()
        rows[0]["appearance_seed"] = min(protected[generation]["appearance_seed"])
        with pytest.raises(ValueError, match="appearance_seed"):
            _seal(tmp_path / generation, rows=rows)


def test_adversarial_manifest_or_archive_digest_mutation_is_refused(tmp_path: Path) -> None:
    _seal(tmp_path)
    manifest_path = tmp_path / "confirmation-g3.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sample_count"] = 255
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest"):
        verify_sealed_surface(tmp_path)

    other = tmp_path / "archive"
    _seal(other)
    with (other / "confirmation-g3.npz.age").open("ab") as stream:
        stream.write(b"mutation")
    with pytest.raises(RuntimeError, match="archive"):
        verify_sealed_surface(other)


def test_adversarial_partial_oracle_pass_is_still_falsified() -> None:
    baseline = _summary(0.52, boundary=0.61, merges=60, splits=7)
    equal_margin = _summary(0.55744, boundary=0.67, merges=59, splits=6)
    one_direction = _summary(0.58, boundary=0.67, merges=59, splits=7)

    assert mechanism_admission(baseline, equal_margin)["passed"] is False
    assert mechanism_admission(baseline, one_direction)["passed"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("boundary", 0.65),  # exactly +0.04, below the +0.05 gate
        ("merges", 60),
        ("splits", 7),
    ],
)
def test_adversarial_each_oracle_clause_falsifies(field: str, value: float) -> None:
    baseline = _summary(0.52, boundary=0.61, merges=60, splits=7)
    values = dict(ap=0.58, boundary=0.67, d32=0.1, bsd=1.0, merges=59, splits=6)
    values[field] = value
    assert mechanism_admission(baseline, _summary(values.pop("ap"), **values))["passed"] is False


def test_adversarial_paired_surface_refuses_omission_duplicate_counts_and_penalty() -> None:
    arms = {
        name: _arm_rows(groups=2, **values)
        for name, values in {
            "candidate": GOOD_CANDIDATE,
            "n1": GOOD_N1,
            "cellpose_sam": GOOD_CELLPOSE,
        }.items()
    }
    bindings = {"n1": {"auth": 1}, "cellpose_sam": {"auth": 2}}
    omitted = {name: list(rows) for name, rows in arms.items()}
    omitted["candidate"].pop()
    with pytest.raises(ValueError, match="expected|identical"):
        build_paired_evaluation(
            omitted, comparator_bindings=bindings, groups_per_condition=2, split="validation"
        )
    duplicate = {name: list(rows) for name, rows in arms.items()}
    duplicate["candidate"][-1] = dict(duplicate["candidate"][0])
    with pytest.raises(ValueError, match="duplicate|condition"):
        build_paired_evaluation(
            duplicate, comparator_bindings=bindings, groups_per_condition=2, split="validation"
        )
    missing_stratum = {
        name: [row for row in rows if row["condition_id"] != "fine-froth"] for name, rows in arms.items()
    }
    with pytest.raises(ValueError, match="expected|fine"):
        build_paired_evaluation(
            missing_stratum, comparator_bindings=bindings, groups_per_condition=2, split="validation"
        )
    failed = failure_row(
        sample_id="x",
        group_id="fine-g0",
        condition_id="fine-froth",
        n_gt=3,
        failure_class="injected",
        message="x",
    )
    failed["merges"] = 0
    with pytest.raises(ValueError, match="frozen penalty"):
        aggregate_rows(
            [
                failed,
                {
                    **failure_row(
                        sample_id="y",
                        group_id="coarse-g0",
                        condition_id="coarse-froth",
                        n_gt=3,
                        failure_class="injected",
                        message="x",
                    )
                },
            ],
            split="confirmation",
        )


def test_adversarial_resume_mismatch_is_refused() -> None:
    config = CandidateConfig(seed=20261216)
    stored = {"config": config.to_contract(), "dataset_sha256": "a" * 64, "base_hashes": ["b" * 64]}

    with pytest.raises(RuntimeError, match="trajectory"):
        assert_resume_compatible(
            stored,
            config=replace(config, learning_rate=4e-4),
            dataset_sha256="a" * 64,
            base_hashes=["b" * 64],
        )


def test_adversarial_development_partial_pass_is_refused() -> None:
    bad = {**GOOD_CANDIDATE, "boundary": 0.89}
    paired = _paired(groups=2, candidate=bad, n1=GOOD_N1, cellpose=GOOD_CELLPOSE)
    assert (
        development_admission(
            paired,
            bootstrap_lower={"n1": 0.04, "cellpose_sam": 0.03},
        )["passed"]
        is False
    )
    with pytest.raises(ValueError, match="both comparators"):
        development_admission(paired, bootstrap_lower={"n1": 0.04})


@pytest.mark.parametrize(
    "key,bad",
    [
        ("mean_ap", 0.59744),
        ("mean_exact_boundary_fscore", 0.89),
        ("mean_d32_relative_error", 0.11),
        ("mean_bsd_wasserstein", 1.1),
        ("fine_froth_mean_merges", 5.0),
        ("coarse_froth_mean_splits", 4.0),
    ],
)
def test_adversarial_each_development_metric_clause_is_required(key: str, bad: float) -> None:
    paired = _paired(groups=2, candidate=GOOD_CANDIDATE, n1=GOOD_N1, cellpose=GOOD_CELLPOSE)
    paired.summaries["candidate"][key] = bad
    assert (
        development_admission(paired, bootstrap_lower={"n1": 0.04, "cellpose_sam": 0.03})["passed"] is False
    )


@pytest.mark.parametrize(
    "bootstrap",
    [
        {"n1": 0.0, "cellpose_sam": 0.03},
        {"n1": 0.04, "cellpose_sam": 0.0},
    ],
)
def test_adversarial_each_development_ci_is_required(bootstrap: dict) -> None:
    paired = _paired(groups=2, candidate=GOOD_CANDIDATE, n1=GOOD_N1, cellpose=GOOD_CELLPOSE)
    assert development_admission(paired, bootstrap_lower=bootstrap)["passed"] is False


def test_adversarial_development_condition_floor_is_required() -> None:
    paired = _paired(groups=2, candidate=GOOD_CANDIDATE, n1=GOOD_N1, cellpose=GOOD_CELLPOSE)
    paired.summaries["candidate"]["condition_mean_ap"]["c00"] = 0.49
    assert (
        development_admission(paired, bootstrap_lower={"n1": 0.04, "cellpose_sam": 0.03})["passed"] is False
    )


def test_adversarial_crash_after_burn_cannot_reopen_confirmation(tmp_path: Path) -> None:
    _seal(tmp_path)
    _burn(tmp_path)

    assert read_confirmation_state(tmp_path)["state"] == "spent"
    with pytest.raises(RuntimeError, match="spent"):
        _burn(tmp_path)


def test_adversarial_confirmation_partial_pass_is_refused() -> None:
    bad = {**GOOD_CANDIDATE, "d32": 0.11}
    assert (
        confirmation_admission(
            _paired(groups=8, candidate=bad, n1=GOOD_N1, cellpose=GOOD_CELLPOSE),
            bootstrap_lower={"n1": 0.02, "cellpose_sam": 0.011828125},
        )["passed"]
        is False
    )


@pytest.mark.parametrize(
    "key,bad",
    [
        ("mean_ap", 0.55),
        ("mean_exact_boundary_fscore", 0.89),
        ("mean_d32_relative_error", 0.11),
        ("mean_bsd_wasserstein", 1.1),
        ("fine_froth_mean_merges", 5.0),
        ("coarse_froth_mean_splits", 4.0),
    ],
)
def test_adversarial_each_confirmation_metric_clause_is_required(key: str, bad: float) -> None:
    paired = _paired(groups=8, candidate=GOOD_CANDIDATE, n1=GOOD_N1, cellpose=GOOD_CELLPOSE)
    paired.summaries["candidate"][key] = bad
    assert (
        confirmation_admission(paired, bootstrap_lower={"n1": 0.02, "cellpose_sam": 0.02})["passed"] is False
    )


@pytest.mark.parametrize(
    "bootstrap",
    [
        {"n1": 0.0, "cellpose_sam": 0.02},
        {"n1": 0.02, "cellpose_sam": 0.011828125},
    ],
)
def test_adversarial_each_confirmation_ci_is_required(bootstrap: dict) -> None:
    paired = _paired(groups=8, candidate=GOOD_CANDIDATE, n1=GOOD_N1, cellpose=GOOD_CELLPOSE)
    assert confirmation_admission(paired, bootstrap_lower=bootstrap)["passed"] is False


def test_adversarial_confirmation_condition_floor_is_required() -> None:
    paired = _paired(groups=8, candidate=GOOD_CANDIDATE, n1=GOOD_N1, cellpose=GOOD_CELLPOSE)
    paired.summaries["candidate"]["condition_mean_ap"]["c00"] = 0.49
    assert (
        confirmation_admission(paired, bootstrap_lower={"n1": 0.02, "cellpose_sam": 0.02})["passed"] is False
    )


def test_adversarial_failed_candidate_or_l2_reuse_is_refused() -> None:
    with pytest.raises(RuntimeError):
        assert_promotable({"passed": False}, reserve_owner="l2")
    with pytest.raises(RuntimeError):
        assert_promotable({"passed": True}, reserve_owner="l2", requested_reserve="l2")
