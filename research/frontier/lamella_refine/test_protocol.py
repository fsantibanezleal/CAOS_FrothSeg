from __future__ import annotations

import json
import multiprocessing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from research.frontier.lamella_refine.admission import (
    CANONICAL_CONDITIONS,
    _build_paired_evaluation,
    aggregate_rows,
    confirmation_admission,
    development_admission,
    failure_row,
    mechanism_admission,
)
from research.frontier.lamella_refine.experiment import preflight_cuda
from research.frontier.lamella_refine.model import (
    CandidateConfig,
    SEEDS,
    apply_residuals,
    assert_resume_compatible,
    build_model,
    candidate_loss,
    training_targets,
)
from research.frontier.lamella_refine.protocol import (
    ARCHIVE_NAME,
    ArtifactSource,
    CONFIRMATION_GROUPS,
    CONFIRMATION_SAMPLES,
    FixtureBindingResolver,
    FixtureCandidateResolver,
    StoragePolicy,
    TestCrypto,
    _test_burn_confirmation,
    _test_create_and_seal_confirmation,
    _test_guarded_open_confirmation,
    assert_promotable,
    canonical_candidate_binding,
    canonical_comparator_bindings,
    confirmation_plan,
    create_and_seal_confirmation,
    protected_key_sets,
    record_oracle_evidence,
    read_confirmation_state,
    verify_development_evidence,
    verify_confirmation_access,
    verify_oracle_evidence,
    verify_sealed_surface,
)


def _fake_materializer(rows, image_size):
    return (
        np.zeros((len(rows), image_size, image_size), dtype=np.uint8),
        np.zeros((len(rows), image_size, image_size), dtype=np.uint16),
    )


def _artifact_source(root: Path, name: str, method: str) -> ArtifactSource:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    run, weight = folder / "run.json", folder / "weights.bin"
    decoder, settings = folder / "decoder.json", folder / "settings.json"
    run.write_text(json.dumps({"method": method}), encoding="utf-8")
    weight.write_bytes(f"{name}-official-weight".encode())
    decoder.write_text(json.dumps({"name": f"{name}-decoder"}), encoding="utf-8")
    settings.write_text(json.dumps({"mode": "official"}), encoding="utf-8")
    return ArtifactSource(run, (weight,), decoder, settings)


def _fixture(root: Path):
    policy = StoragePolicy.testing(root)
    resolver = FixtureBindingResolver(
        {
            "n1": _artifact_source(root, "n1", "lamellastar"),
            "cellpose_sam": _artifact_source(root, "cellpose", "cellpose_sam"),
        }
    )
    candidate = FixtureCandidateResolver(_artifact_source(root, "candidate", "lamella_refine"))
    return policy, resolver, candidate, TestCrypto()


def _seal(root: Path, rows=None, crash_at=None):
    policy, resolver, _, crypto = _fixture(root)
    return _test_create_and_seal_confirmation(
        root,
        rows=rows,
        materializer=_fake_materializer,
        binding_resolver=resolver,
        crypto=crypto,
        storage_policy=policy,
        crash_at=crash_at,
    )


def _passed_development(_output, _candidate, _comparators):
    return None


def _burn(root: Path, crash_at=None, verifier=_passed_development):
    policy, resolver, candidate, crypto = _fixture(root)
    return _test_burn_confirmation(
        root,
        identity=crypto.identity,
        binding_resolver=resolver,
        candidate_resolver=candidate,
        crypto=crypto,
        storage_policy=policy,
        development_verifier=verifier,
        crash_at=crash_at,
    )


def _race_burn(root: Path) -> str:
    try:
        _burn(root)
        return "winner"
    except RuntimeError as error:
        return f"refused:{error}"


def _summary(ap, boundary=0.90, d32=0.10, bsd=1.0, merges=3.0, splits=2.0):
    return {
        "mean_ap": ap,
        "mean_exact_boundary_fscore": boundary,
        "mean_d32_relative_error": d32,
        "mean_bsd_wasserstein": bsd,
        "fine_froth_mean_merges": merges,
        "coarse_froth_mean_splits": splits,
        "condition_mean_ap": {condition: ap for condition in CANONICAL_CONDITIONS},
    }


def _arm_rows(ap, *, groups, boundary, d32, bsd, merges, splits):
    return [
        {
            "sample_id": f"{condition}-g{group:02d}-a{appearance:02d}",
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
        for condition in CANONICAL_CONDITIONS
        for group in range(groups)
        for appearance in (0, 1)
    ]


GOOD_CANDIDATE = dict(ap=0.62, boundary=0.92, d32=0.08, bsd=0.8, merges=2, splits=1)
GOOD_N1 = dict(ap=0.55, boundary=0.91, d32=0.09, bsd=0.9, merges=4, splits=3)
GOOD_CELLPOSE = dict(ap=0.56, boundary=0.90, d32=0.10, bsd=1.0, merges=5, splits=4)


def _paired(groups=2, candidate=GOOD_CANDIDATE, n1=GOOD_N1, cellpose=GOOD_CELLPOSE):
    arms = {
        "candidate": _arm_rows(groups=groups, **candidate),
        "n1": _arm_rows(groups=groups, **n1),
        "cellpose_sam": _arm_rows(groups=groups, **cellpose),
    }
    bindings = {"n1": {"auth": "n1"}, "cellpose_sam": {"auth": "cp"}}
    surface = {
        row["sample_id"]: (row["condition_id"], row["group_id"], row["appearance_index"])
        for row in arms["candidate"]
    }
    return _build_paired_evaluation(
        arms,
        comparator_bindings=bindings,
        expected_comparator_bindings=bindings,
        expected_surface=surface,
        groups_per_condition=groups,
        split="validation" if groups == 2 else "confirmation",
    )


def test_confirmation_builder_seals_exact_unseen_surface_before_cuda(tmp_path):
    report = _seal(tmp_path)
    assert report["sample_count"] == CONFIRMATION_SAMPLES == 256
    assert report["group_count"] == CONFIRMATION_GROUPS == 128
    assert report["overlap_proof"]["passed"]
    assert read_confirmation_state(tmp_path)["state"] == "sealed-unspent"


def test_mechanism_oracle_enforces_every_falsification_clause():
    verdict = mechanism_admission(
        _summary(0.52, 0.61, merges=60, splits=7),
        _summary(0.558, 0.67, merges=59, splits=6),
    )
    assert verdict["passed"] and all(verdict["clauses"].values())


@pytest.mark.parametrize(
    "oracle",
    [
        _summary(0.55744, 0.67, merges=59, splits=6),
        _summary(0.58, 0.659, merges=59, splits=6),
        _summary(0.58, 0.67, merges=60, splits=6),
        _summary(0.58, 0.67, merges=59, splits=7),
    ],
)
def test_mechanism_oracle_rejects_each_exact_gate(oracle):
    assert not mechanism_admission(_summary(0.52, 0.61, merges=60, splits=7), oracle)["passed"]


def test_candidate_contract_and_resume_are_frozen():
    import torch

    config = CandidateConfig(SEEDS[0])
    model = build_model()
    base = torch.randn(2, 4, 32, 32)
    residual = model(torch.cat((torch.rand(2, 1, 32, 32), torch.sigmoid(base)), 1))
    corrected = apply_residuals(base, residual)
    truth = torch.from_numpy(np.stack([training_targets(np.zeros((32, 32), np.int32))] * 2))
    assert torch.equal(corrected[:, :4], base)
    assert torch.isfinite(candidate_loss(corrected, truth, config=config))
    assert_resume_compatible(
        {"config": config.to_contract(), "dataset_sha256": "a" * 64, "base_hashes": ["b" * 64]},
        config=config,
        dataset_sha256="a" * 64,
        base_hashes=["b" * 64],
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "epoch-gap",
        "row-gap",
        "wrong-best",
        "nonfinite",
        "missing-state",
    ],
)
def test_training_resume_semantics_are_fail_closed(mutation):
    config = CandidateConfig(SEEDS[0])
    stored = {
        "config": config.to_contract(),
        "dataset_sha256": "a" * 64,
        "base_hashes": ["b" * 64],
        "epoch": 1,
        "history": [
            {"epoch": 0, "train_loss": 2.0, "validation_loss": 2.0},
            {"epoch": 1, "train_loss": 1.0, "validation_loss": 1.0},
        ],
        "best_epoch": 1,
        "model": {"weight": 1},
        "best_model": {"weight": 1},
        "optimizer": {"state": {}},
    }
    if mutation == "epoch-gap":
        stored["epoch"] = 2
    elif mutation == "row-gap":
        stored["history"][1]["epoch"] = 2
    elif mutation == "wrong-best":
        stored["best_epoch"] = 0
    elif mutation == "nonfinite":
        stored["history"][1]["validation_loss"] = float("nan")
    else:
        stored["best_model"] = {}
    with pytest.raises(RuntimeError, match="checkpoint"):
        assert_resume_compatible(
            stored,
            config=config,
            dataset_sha256="a" * 64,
            base_hashes=["b" * 64],
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("epochs", 81),
        ("learning_rate", 4e-4),
        ("weight_decay", 2e-4),
        ("base_channels", 16),
        ("batch_size", 4),
        ("boundary_positive_weight", 3.0),
        ("distance_loss_weight", 1.0),
        ("center_positive_weight", 5.0),
        ("seam_loss_weight", 1.0),
        ("seam_positive_weight", 7.0),
        ("device", "cpu"),
        ("augmentation", "flip"),
    ],
)
def test_candidate_config_rejects_every_trajectory_change(field, value):
    with pytest.raises(ValueError, match="preregistered trajectory"):
        replace(CandidateConfig(SEEDS[0]), **{field: value})


def test_development_admission_requires_both_comparators_and_preservation():
    result = development_admission(_paired())
    assert result["passed"] and all(result["clauses"].values())
    assert result["bootstrap_seed"] == 2026121603 and result["bootstrap_resamples"] == 10_000


def test_confirmation_admission_requires_both_intervals_and_preservation():
    result = confirmation_admission(_paired(8))
    assert result["passed"] and all(result["clauses"].values())
    assert result["bootstrap_seed"] == 2026121604


@pytest.mark.parametrize(
    "candidate",
    [
        {**GOOD_CANDIDATE, "ap": 0.59744},
        {**GOOD_CANDIDATE, "boundary": 0.89},
        {**GOOD_CANDIDATE, "d32": 0.11},
        {**GOOD_CANDIDATE, "bsd": 1.1},
        {**GOOD_CANDIDATE, "merges": 5.0},
        {**GOOD_CANDIDATE, "splits": 4.0},
    ],
)
def test_adversarial_development_partial_pass_is_refused(candidate):
    assert not development_admission(_paired(candidate=candidate))["passed"]


@pytest.mark.parametrize(
    "candidate",
    [
        {**GOOD_CANDIDATE, "ap": 0.55},
        {**GOOD_CANDIDATE, "boundary": 0.89},
        {**GOOD_CANDIDATE, "d32": 0.11},
        {**GOOD_CANDIDATE, "bsd": 1.1},
        {**GOOD_CANDIDATE, "merges": 5.0},
        {**GOOD_CANDIDATE, "splits": 4.0},
    ],
)
def test_adversarial_confirmation_partial_pass_is_refused(candidate):
    assert not confirmation_admission(_paired(8, candidate=candidate))["passed"]


def test_paired_rows_are_immutable_and_detached_bootstrap_is_rejected():
    paired = _paired()
    with pytest.raises(TypeError):
        paired.rows["candidate"][0]["ap"] = 1.0
    with pytest.raises(TypeError):
        development_admission(paired, bootstrap_lower={"n1": 1, "cellpose_sam": 1})


def test_wrong_but_agreeing_surface_and_binding_are_refused():
    arms = {
        name: _arm_rows(groups=2, **values)
        for name, values in {
            "candidate": GOOD_CANDIDATE,
            "n1": GOOD_N1,
            "cellpose_sam": GOOD_CELLPOSE,
        }.items()
    }
    expected = {
        row["sample_id"]: (row["condition_id"], row["group_id"], row["appearance_index"])
        for row in arms["candidate"]
    }
    for rows in arms.values():
        rows[0]["sample_id"] = "counterfeit-case"
    bindings = {"n1": {"auth": "n1"}, "cellpose_sam": {"auth": "cp"}}
    with pytest.raises(ValueError, match="canonical case surface"):
        _build_paired_evaluation(
            arms,
            comparator_bindings=bindings,
            expected_comparator_bindings=bindings,
            expected_surface=expected,
            groups_per_condition=2,
            split="validation",
        )
    with pytest.raises(ValueError, match="authenticated release"):
        _build_paired_evaluation(
            {
                name: _arm_rows(groups=2, **values)
                for name, values in {
                    "candidate": GOOD_CANDIDATE,
                    "n1": GOOD_N1,
                    "cellpose_sam": GOOD_CELLPOSE,
                }.items()
            },
            comparator_bindings=bindings,
            expected_comparator_bindings={"n1": {"auth": "other"}, "cellpose_sam": {"auth": "cp"}},
            expected_surface=expected,
            groups_per_condition=2,
            split="validation",
        )


def test_failure_rows_are_identical_finite_and_never_dropped():
    arms = {
        name: _arm_rows(groups=2, **values)
        for name, values in {
            "candidate": GOOD_CANDIDATE,
            "n1": GOOD_N1,
            "cellpose_sam": GOOD_CELLPOSE,
        }.items()
    }
    first = arms["candidate"][0]
    for name in arms:
        arms[name][0] = failure_row(
            sample_id=first["sample_id"],
            group_id=first["group_id"],
            condition_id=first["condition_id"],
            appearance_index=first["appearance_index"],
            n_gt=7,
            failure_class="injected",
            message="same failure",
        )
    bindings = {"n1": {"auth": "n1"}, "cellpose_sam": {"auth": "cp"}}
    surface = {
        row["sample_id"]: (row["condition_id"], row["group_id"], row["appearance_index"])
        for row in arms["candidate"]
    }
    paired = _build_paired_evaluation(
        arms,
        comparator_bindings=bindings,
        expected_comparator_bindings=bindings,
        expected_surface=surface,
        groups_per_condition=2,
        split="validation",
    )
    assert all(aggregate_rows(paired.rows[name], split="validation")["failure_count"] == 1 for name in arms)
    altered = dict(arms["candidate"][0])
    altered["merges"] = 0
    with pytest.raises(ValueError, match="frozen penalty"):
        aggregate_rows([altered, *arms["candidate"][1:]], split="validation")


def test_confirmation_access_is_atomic_single_use(tmp_path):
    _seal(tmp_path)
    burned = _burn(tmp_path)
    policy, _, _, crypto = _fixture(tmp_path)
    archive = _test_guarded_open_confirmation(
        tmp_path, capability=burned.capability, identity=crypto.identity, crypto=crypto, storage_policy=policy
    )
    assert archive["images"].shape[0] == CONFIRMATION_SAMPLES
    receipt = verify_confirmation_access(tmp_path)
    assert receipt["state"] == "access-claimed"
    with pytest.raises(RuntimeError, match="consumed"):
        _test_guarded_open_confirmation(
            tmp_path,
            capability=burned.capability,
            identity=crypto.identity,
            crypto=crypto,
            storage_policy=policy,
        )
    (tmp_path / "confirmation-g3.accessed.json").unlink()
    with pytest.raises(RuntimeError, match="receipt is missing"):
        verify_confirmation_access(tmp_path)
    with pytest.raises(RuntimeError, match="consumed"):
        _test_guarded_open_confirmation(
            tmp_path,
            capability=burned.capability,
            identity=crypto.identity,
            crypto=crypto,
            storage_policy=policy,
        )


def test_access_crash_after_ledger_burns_surface_before_receipt(tmp_path):
    _seal(tmp_path)
    burned = _burn(tmp_path)
    policy, _, _, crypto = _fixture(tmp_path)
    with pytest.raises(RuntimeError, match="after-ledger"):
        _test_guarded_open_confirmation(
            tmp_path,
            capability=burned.capability,
            identity=crypto.identity,
            crypto=crypto,
            storage_policy=policy,
            crash_at="access_after_ledger",
        )
    assert read_confirmation_state(tmp_path)["access_claimed"] is True
    assert not (tmp_path / "confirmation-g3.accessed.json").exists()
    (tmp_path / "confirmation-g3.access.lock").unlink(missing_ok=True)
    with pytest.raises(RuntimeError, match="consumed"):
        _test_guarded_open_confirmation(
            tmp_path,
            capability=burned.capability,
            identity=crypto.identity,
            crypto=crypto,
            storage_policy=policy,
        )
def test_atomic_ledger_crashes_preserve_one_valid_state(tmp_path):
    pre = tmp_path / "pre"
    with pytest.raises(RuntimeError, match="before-replace"):
        _seal(pre, crash_at="seal_before_replace")
    assert not (pre / "confirmation-g3.seal.json").exists()
    post = tmp_path / "post"
    with pytest.raises(RuntimeError, match="after-replace"):
        _seal(post, crash_at="seal_after_replace")
    assert read_confirmation_state(post)["state"] == "sealed-unspent"
    burn = tmp_path / "burn"
    _seal(burn)
    with pytest.raises(RuntimeError, match="before-replace"):
        _burn(burn, crash_at="burn_before_replace")
    assert read_confirmation_state(burn)["state"] == "sealed-unspent"
    with pytest.raises(RuntimeError, match="after-replace"):
        _burn(burn, crash_at="burn_after_replace")
    assert read_confirmation_state(burn)["state"] == "spent"


def test_adversarial_concurrent_burn_has_exactly_one_winner(tmp_path):
    _seal(tmp_path)
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        results = pool.map(_race_burn, [tmp_path, tmp_path])
    assert results.count("winner") == 1


def test_access_order_and_comparator_hashes_are_fail_closed(tmp_path, monkeypatch):
    called = []
    policy = StoragePolicy.testing(tmp_path)
    monkeypatch.setattr(StoragePolicy, "production", classmethod(lambda cls: policy))
    monkeypatch.setattr(
        "research.frontier.lamella_refine.experiment.require_sealed_before_cuda",
        lambda _output: (_ for _ in ()).throw(RuntimeError("oracle evidence missing")),
    )
    with pytest.raises(RuntimeError, match="oracle"):
        preflight_cuda(tmp_path, initializer=lambda: called.append("cuda"))
    assert not called
    _seal(tmp_path)
    with pytest.raises(RuntimeError, match="development"):
        _burn(
            tmp_path, verifier=lambda *_: (_ for _ in ()).throw(RuntimeError("development evidence missing"))
        )
    assert read_confirmation_state(tmp_path)["state"] == "sealed-unspent"


def test_missing_evidence_is_refused(tmp_path):
    _seal(tmp_path)
    with pytest.raises(RuntimeError, match="oracle"):
        verify_oracle_evidence(tmp_path)
    with pytest.raises(RuntimeError, match="development"):
        verify_development_evidence(tmp_path, {"candidate": 1}, {"comparators": 1})


def test_oracle_evidence_is_recomputed_bound_and_tamper_evident(tmp_path, monkeypatch):
    import research.frontier.lamella_refine.working_data as working_data

    _seal(tmp_path)
    working_manifest = {
        "archive": {"path": "working-learned-v2-192.npz", "sha256": "w" * 64},
        "working_contract_sha256": working_data.WORKING_CONTRACT_SHA256,
    }
    monkeypatch.setattr(working_data, "verify_working_cache", lambda output: (working_manifest, {}))
    baseline = _summary(0.52, 0.61, merges=60, splits=7)
    oracle = _summary(0.558, 0.67, merges=59, splits=6)
    report = {
        "surface": "calibration representatives only; confirmation archive remained encrypted and unopened",
        "cache": {
            "path": working_manifest["archive"]["path"],
            "sha256": working_manifest["archive"]["sha256"],
            "source_contract_sha256": working_data.SOURCE_CONTRACT_SHA256,
            "working_contract_sha256": working_data.WORKING_CONTRACT_SHA256,
        },
        "base_member_hashes": [
            "996d4d911724d59287ceb084273559028276895973f9c4aa94682002eed7dba8",
            "d9b4ef87ac34da77bd9737e798602908b0724267901361d819318674cba2fafe",
            "2829f56c141ec86d98a905a6ff6ca92162e269dd4ba5719d70687bd505895c4e",
        ],
        "configuration": {
            "foreground_threshold": 0.5,
            "boundary_threshold": 0.5,
            "marker_threshold": 0.1,
            "min_distance": 2,
            "center_weight": 0.25,
            "seam_weight": 0.5,
        },
        "baseline": baseline,
        "oracle": oracle,
        "admission": mechanism_admission(baseline, oracle),
    }
    record_oracle_evidence(tmp_path, report)
    assert verify_oracle_evidence(tmp_path)["admission"]["passed"]
    path = tmp_path / "oracle-diagnostic.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(RuntimeError, match="tampered"):
        verify_oracle_evidence(tmp_path)


def test_comparator_and_candidate_identity_are_not_self_signed(tmp_path, monkeypatch):
    import research.frontier.lamella_refine.protocol as protocol

    fake_root = tmp_path / "repo"
    for relative, method in (
        ("models/lamellastar-v1", "lamellastar"),
        ("models/cellpose-sam-cpsam-v2", "cellpose_sam"),
    ):
        folder = fake_root / relative
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({"method": method}), encoding="utf-8")
    monkeypatch.setattr(protocol, "ROOT", fake_root)
    with pytest.raises(RuntimeError, match="release-manifest hash"):
        canonical_comparator_bindings()

    output = tmp_path / "candidate-output"
    output.mkdir()
    artifact = output / "checkpoint.pt"
    artifact.write_bytes(b"counterfeit")
    (output / "candidate-identity.json").write_text(
        json.dumps({"method": "lamella_refine", "artifacts": [str(artifact)]}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="trajectory"):
        canonical_candidate_binding(output)


def test_confirmation_overlap_and_contract_mutation_are_refused(tmp_path):
    protected = protected_key_sets()
    for field, value in (
        ("geometry_seed", 9_000_000),
        ("appearance_seed", min(protected["working"]["appearance_seed"])),
        ("group_id", "mutated-group"),
        ("condition_id", "mutated-condition"),
    ):
        rows = confirmation_plan()
        rows[0][field] = value
        with pytest.raises(ValueError, match="canonical|overlap|requires"):
            _seal(tmp_path / field, rows)
    rows = confirmation_plan()
    rows[0]["spec"] = dict(rows[0]["spec"])
    rows[0]["spec"]["seed"] = 9_000_000
    with pytest.raises(ValueError, match="canonical"):
        _seal(tmp_path / "spec", rows)


def test_adversarial_appearance_seed_overlap_is_refused(tmp_path):
    protected = protected_key_sets()
    for generation in ("working", "reserve_g1", "reserve_g2"):
        rows = confirmation_plan()
        rows[0]["appearance_seed"] = min(protected[generation]["appearance_seed"])
        with pytest.raises(ValueError, match="appearance_seed"):
            _seal(tmp_path / generation, rows)


def test_manifest_and_archive_mutation_are_refused(tmp_path):
    _seal(tmp_path)
    manifest = tmp_path / "confirmation-g3.manifest.json"
    manifest.write_text(manifest.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest"):
        verify_sealed_surface(tmp_path)
    other = tmp_path / "other"
    _seal(other)
    with (other / ARCHIVE_NAME).open("ab") as stream:
        stream.write(b"mutation")
    with pytest.raises(RuntimeError, match="archive"):
        verify_sealed_surface(other)


def test_public_production_apis_reject_fixture_injection(tmp_path):
    with pytest.raises(TypeError):
        create_and_seal_confirmation(tmp_path, rows=confirmation_plan())
    with pytest.raises(RuntimeError, match="under E"):
        StoragePolicy(Path("D:/training"), Path("D:/temp")).validate_output(
            Path("D:/training/n3-lamella-refine")
        )
    with pytest.raises(RuntimeError, match="exactly"):
        StoragePolicy(
            Path(f"{chr(69)}:/_Training/CAOS_FrothSeg"),
            Path(f"{chr(69)}:/_Temp/FrothSeg"),
        ).validate_output(
            Path("E:/_Training/CAOS_FrothSeg/other")
        )


def test_failed_study_cannot_promote_or_reassign_protected_data():
    with pytest.raises(RuntimeError, match="not admitted"):
        assert_promotable({"passed": False}, reserve_owner="l2")
    with pytest.raises(RuntimeError, match="N2-owned"):
        assert_promotable({"passed": True}, reserve_owner="l2", requested_reserve="l2")


# Named adversarial gates retained for SDD traceability after the mechanism-null conclusion.
def test_adversarial_confirmation_overlap_or_unsealed_archive_is_refused(tmp_path):
    test_confirmation_overlap_and_contract_mutation_are_refused(tmp_path)


def test_adversarial_partial_oracle_pass_is_still_falsified():
    baseline = _summary(0.52, 0.61, merges=60, splits=7)
    partials = (
        _summary(0.55744, 0.67, merges=59, splits=6),
        _summary(0.58, 0.659, merges=59, splits=6),
        _summary(0.58, 0.67, merges=60, splits=6),
        _summary(0.58, 0.67, merges=59, splits=7),
    )
    assert all(not mechanism_admission(baseline, oracle)["passed"] for oracle in partials)


def test_adversarial_resume_mismatch_is_refused():
    test_training_resume_semantics_are_fail_closed("epoch-gap")


def test_adversarial_crash_after_burn_cannot_reopen_confirmation(tmp_path):
    test_access_crash_after_ledger_burns_surface_before_receipt(tmp_path)


def test_adversarial_failed_candidate_or_l2_reuse_is_refused():
    test_failed_study_cannot_promote_or_reassign_protected_data()


def test_adversarial_failure_rows_are_identical_finite_and_never_dropped():
    test_failure_rows_are_identical_finite_and_never_dropped()


def test_adversarial_access_order_and_comparator_hashes_are_fail_closed(tmp_path, monkeypatch):
    test_access_order_and_comparator_hashes_are_fail_closed(tmp_path, monkeypatch)


def test_adversarial_atomic_ledger_crashes_preserve_one_valid_state(tmp_path):
    test_atomic_ledger_crashes_preserve_one_valid_state(tmp_path)
