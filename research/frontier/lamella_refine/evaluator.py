"""Common development and single-use confirmation evaluation for LamellaRefine."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from fslab.learning.multitask_models import (  # noqa: E402
    build_model as build_multitask_model,
    probabilities_to_instances,
)
from fslab.science.segment import full_instance_metrics  # noqa: E402

from .admission import (  # noqa: E402
    build_paired_evaluation,
    confirmation_admission,
    development_admission,
    failure_row,
)
from .experiment import load_confirmation_models, preflight_cuda  # noqa: E402
from .oracle import decode_oracle  # noqa: E402
from .protocol import (  # noqa: E402
    ARCHIVE_NAME,
    SEAL_NAME,
    StoragePolicy,
    atomic_write_json,
    burn_confirmation,
    canonical_candidate_binding,
    canonical_comparator_bindings,
    guarded_open_confirmation,
    read_confirmation_state,
    record_development_evidence,
    verify_development_evidence,
    verify_confirmation_access,
    verify_sealed_surface,
)
from .training import (  # noqa: E402
    BASE_HASHES,
    SEEDS,
    load_frozen_fields,
    load_member,
    member_logits,
)
from .working_data import verify_working_cache  # noqa: E402

DEVELOPMENT_RESULT = "development-result.json"
DEVELOPMENT_RESULT_SEAL = "development-result.seal.json"
CONFIRMATION_RESULT = "confirmation-result.json"
CONFIRMATION_RESULT_SEAL = "confirmation-result.seal.json"
N1_SEEDS = (20260725, 20260726, 20260727)


def _code_hashes() -> dict[str, str]:
    paths = {
        "evaluator.py": Path(__file__).resolve(),
        "admission.py": Path(__file__).with_name("admission.py"),
        "protocol.py": Path(__file__).with_name("protocol.py"),
        "model.py": Path(__file__).with_name("model.py"),
        "training.py": Path(__file__).with_name("training.py"),
        "working_data.py": Path(__file__).with_name("working_data.py"),
        "segment.py": PIPELINE / "fslab/science/segment.py",
        "multitask_models.py": PIPELINE / "fslab/learning/multitask_models.py",
        "cellpose_sam.py": PIPELINE / "fslab/foundation/cellpose_sam.py",
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _optional_sha256(path: Path) -> str | None:
    return _sha256(path) if path.is_file() else None


def _authenticated_candidate(output: Path) -> tuple[dict, dict]:
    """Authenticate the terminal training report and return its frozen identity."""

    binding = canonical_candidate_binding(output)
    report_path = output / "training-run.json"
    seal_path = output / "training-run.seal.json"
    identity_path = output / "candidate-identity.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if (
        report.get("state") != "trained"
        or seal.get("report_sha256") != _sha256(report_path)
        or seal.get("training_code_sha256") != _sha256(Path(__file__).with_name("training.py"))
        or report.get("candidate_identity_sha256") != _sha256(identity_path)
        or report.get("candidate_resume_history_sha256") != identity.get("resume_history_sha256")
        or report.get("calibration", {}).get("configuration") != identity.get("calibration")
    ):
        raise RuntimeError("training result, seal, and candidate identity are inconsistent")
    return binding, identity


def _metadata(surface: Mapping[str, np.ndarray], index: int) -> dict:
    return {
        "sample_id": str(surface["sample_ids"][index]),
        "group_id": str(surface["group_ids"][index]),
        "condition_id": str(surface["conditions"][index]),
        "appearance_index": int(surface["appearance_indices"][index]),
    }


def _score_one(prediction: np.ndarray, truth: np.ndarray, metadata: Mapping) -> dict:
    """Score one label image or return the one frozen finite penalty row."""

    n_gt = int(np.count_nonzero(np.unique(truth) > 0))
    try:
        prediction = np.asarray(prediction)
        if (
            prediction.shape != truth.shape
            or not np.issubdtype(prediction.dtype, np.number)
            or not np.isfinite(prediction).all()
            or np.any(prediction < 0)
            or np.any(prediction != np.floor(prediction))
            or int(np.max(prediction, initial=0)) == 0
        ):
            raise ValueError("prediction is empty, non-finite, non-integral, negative, or mis-shaped")
        metrics = full_instance_metrics(
            prediction.astype(np.int32, copy=False),
            truth.astype(np.int32, copy=False),
            boundary_tolerance_px=1e-9,
        )
        required = (
            "ap",
            "ap50",
            "ap75",
            "pq",
            "sq",
            "rq",
            "boundary_precision",
            "boundary_recall",
            "boundary_fscore",
            "count_absolute_error",
            "count_relative_error",
            "d32_relative_error",
            "bsd_wasserstein",
            "merges",
            "splits",
        )
        if any(metrics.get(name) is None or not np.isfinite(metrics[name]) for name in required):
            raise ValueError("metric contract returned a missing or non-finite value")
        return {**metadata, "failed": False, **metrics}
    except Exception as error:
        return failure_row(
            **metadata,
            n_gt=n_gt,
            failure_class=type(error).__name__,
            message=str(error),
        )


def _score_predictions(
    predictions: Sequence[np.ndarray | BaseException],
    surface: Mapping[str, np.ndarray],
) -> list[dict]:
    if len(predictions) != len(surface["labels"]):
        raise RuntimeError("prediction count differs from the authenticated input surface")
    rows = []
    for index, prediction in enumerate(predictions):
        metadata = _metadata(surface, index)
        if isinstance(prediction, BaseException):
            n_gt = int(np.count_nonzero(np.unique(surface["labels"][index]) > 0))
            rows.append(
                failure_row(
                    **metadata,
                    n_gt=n_gt,
                    failure_class=type(prediction).__name__,
                    message=str(prediction),
                )
            )
        else:
            rows.append(_score_one(prediction, surface["labels"][index], metadata))
    return rows


def _batch_predictions(
    count: int,
    *,
    batch_size: int,
    runner: Callable[[int, int], Sequence[np.ndarray]],
) -> list[np.ndarray | BaseException]:
    """Run each case exactly once; a failed batch remains failed without retry."""

    predictions: list[np.ndarray | BaseException] = []
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        try:
            block = list(runner(start, stop))
            if len(block) != stop - start:
                raise RuntimeError("engine returned the wrong batch length")
            predictions.extend(block)
        except Exception as error:
            predictions.extend([error] * (stop - start))
    return predictions


def _n1_predictions(
    base_logits: np.ndarray,
    *,
    base_errors: Sequence[BaseException | None] | None = None,
) -> list[np.ndarray | BaseException]:
    run = json.loads((ROOT / "models/lamellastar-v1/run.json").read_text(encoding="utf-8"))
    calibration = run["calibration"]
    configuration = {
        name: calibration[name]
        for name in (
            "foreground_threshold",
            "boundary_threshold",
            "marker_threshold",
            "min_distance",
            "center_weight",
        )
    }
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(base_logits, -30, 30)))
    predictions: list[np.ndarray | BaseException] = []
    errors = list(base_errors or [None] * len(probabilities))
    if len(errors) != len(probabilities):
        raise RuntimeError("N1 field error map differs from the evaluation surface")
    for index, probability in enumerate(probabilities):
        if errors[index] is not None:
            predictions.append(errors[index])
            continue
        try:
            predictions.append(probabilities_to_instances(probability, **configuration))
        except Exception as error:
            predictions.append(error)
    return predictions


def _candidate_predictions(
    output: Path,
    images: np.ndarray,
    base_logits: np.ndarray,
    *,
    device,
    base_errors: Sequence[BaseException | None] | None = None,
) -> list[np.ndarray | BaseException]:
    import torch

    _, identity = _authenticated_candidate(output)
    configuration = identity.get("calibration", {})
    if set(configuration) != {
        "foreground_threshold",
        "boundary_threshold",
        "marker_threshold",
        "min_distance",
        "center_weight",
        "seam_weight",
    }:
        raise RuntimeError("a complete frozen training result is required for evaluation")
    image_tensor = torch.from_numpy(images.astype(np.float32)[:, None] / 255.0)
    base_tensor = torch.from_numpy(base_logits.astype(np.float32, copy=False))
    models = []
    for seed in SEEDS:
        model, _ = load_member(output, seed, device=device)
        models.append(model)
    errors = list(base_errors or [None] * len(images))
    if len(errors) != len(images):
        raise RuntimeError("candidate field error map differs from the evaluation surface")

    def run_block(start: int, stop: int):
        failures = [error for error in errors[start:stop] if error is not None]
        if failures:
            raise failures[0]
        logits = [
            member_logits(
                model,
                image_tensor[start:stop],
                base_tensor[start:stop],
                device=device,
            )
            for model in models
        ]
        probabilities = 1.0 / (
            1.0 + np.exp(-np.clip(np.mean(logits, axis=0), -30, 30))
        )
        return [decode_oracle(probability, **configuration) for probability in probabilities]

    return _batch_predictions(len(images), batch_size=8, runner=run_block)


def _fresh_n1_fields(
    images: np.ndarray,
) -> tuple[np.ndarray, list[BaseException | None]]:
    """Compute fresh N1 fields once per member/case without making CUDA visible."""

    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("fresh confirmation N1 fields must be prepared before CUDA initialization")
    tensor = torch.from_numpy(images.astype(np.float32)[:, None] / 255.0)
    members = []
    for seed, expected_hash in zip(N1_SEEDS, BASE_HASHES, strict=True):
        path = ROOT / "models/lamellastar-v1" / "members" / f"seed-{seed}" / "weights.npz"
        if _sha256(path) != expected_hash:
            raise RuntimeError("published N1 member changed before confirmation")
        model = build_multitask_model("lamellastar", 24)
        with np.load(path, allow_pickle=False) as archive:
            model.load_state_dict({name: torch.from_numpy(archive[name]) for name in archive.files})
        members.append(model.eval())
    base_logits = np.zeros((len(images), 4, 192, 192), dtype=np.float32)
    errors: list[BaseException | None] = [None] * len(images)
    with torch.inference_mode():
        for start in range(0, len(images), 8):
            stop = min(start + 8, len(images))
            try:
                probabilities = [
                    torch.sigmoid(model(tensor[start:stop])).numpy() for model in members
                ]
                stacked = np.clip(np.stack(probabilities), 1e-6, 1 - 1e-6)
                base_logits[start:stop] = np.log(stacked / (1 - stacked)).mean(axis=0)
            except Exception as error:
                errors[start:stop] = [error] * (stop - start)
    return base_logits, errors


def _cellpose_loader():
    import cellpose
    from cellpose import models

    canonical_comparator_bindings()
    run = json.loads((ROOT / "models/cellpose-sam-cpsam-v2/run.json").read_text(encoding="utf-8"))
    if str(cellpose.version) != str(run["engine_version"]):
        raise RuntimeError("installed Cellpose engine version differs from the sealed release")
    checkpoint = ROOT / str(run["pretrained_model"]["path_local_cache"]).replace("\\", "/")
    model = models.CellposeModel(gpu=True, pretrained_model=str(checkpoint), use_bfloat16=True)
    if model.device.type != "cuda":
        raise RuntimeError("official Cellpose-SAM did not select CUDA")
    return model


def _cellpose_predictions(images: np.ndarray, *, loader: Callable = _cellpose_loader):
    model = loader()
    run = json.loads((ROOT / "models/cellpose-sam-cpsam-v2/run.json").read_text(encoding="utf-8"))
    settings = dict(run["parameters"])
    normalized = images.astype(np.float32) / 255.0

    def run_block(start: int, stop: int):
        masks, _, _ = model.eval(
            [image for image in normalized[start:stop]],
            batch_size=settings["batch_size"],
            channel_axis=None,
            normalize=settings["normalize"],
            diameter=settings["diameter"],
            flow_threshold=settings["flow_threshold"],
            cellprob_threshold=settings["cellprob_threshold"],
            min_size=settings["min_size"],
        )
        return [np.asarray(mask) for mask in masks]

    return _batch_predictions(len(images), batch_size=int(settings["batch_size"]), runner=run_block)


def _evaluate_surface(
    output: Path,
    surface: Mapping[str, np.ndarray],
    base_logits: np.ndarray,
    *,
    device,
    base_errors: Sequence[BaseException | None] | None = None,
    cellpose_loader: Callable = _cellpose_loader,
) -> dict[str, list[dict]]:
    if tuple(base_logits.shape) != (len(surface["images"]), 4, 192, 192):
        raise RuntimeError("N1 fields do not match the authenticated evaluation surface")
    candidate = _candidate_predictions(
        output,
        surface["images"],
        base_logits,
        device=device,
        base_errors=base_errors,
    )
    n1 = _n1_predictions(base_logits, base_errors=base_errors)
    # Model construction failure is a blocker. Per-batch inference failures are retained rows.
    cellpose = _cellpose_predictions(surface["images"], loader=cellpose_loader)
    return {
        "candidate": _score_predictions(candidate, surface),
        "n1": _score_predictions(n1, surface),
        "cellpose_sam": _score_predictions(cellpose, surface),
    }


def _write_result(output: Path, name: str, seal_name: str, document: Mapping) -> dict:
    path, seal_path = output / name, output / seal_name
    complete = {
        **dict(document),
        "code_sha256": _code_hashes(),
        "environment": {
            "python": platform.python_version(),
            "sys_executable": sys.executable,
            "numpy": np.__version__,
        },
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != complete or existing.get("code_sha256") != _code_hashes():
            raise RuntimeError(f"immutable result already exists: {name}")
    elif seal_path.exists():
        raise RuntimeError(f"result seal exists without its document: {name}")
    else:
        atomic_write_json(path, complete)
    expected_seal = {
        "schema": "frothseg.lamella-refine-result-seal/v1",
        "result": name,
        "result_sha256": _sha256(path),
        "code_sha256": complete["code_sha256"],
    }
    if not seal_path.exists():
        atomic_write_json(seal_path, expected_seal)
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal != expected_seal:
        raise RuntimeError(f"result seal is stale or tampered: {name}")
    return complete


def _load_existing_result(output: Path, name: str, seal_name: str) -> dict | None:
    path, seal_path = output / name, output / seal_name
    if not path.exists() and not seal_path.exists():
        return None
    if not path.is_file():
        raise RuntimeError(f"result seal exists without its document: {name}")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("code_sha256") != _code_hashes():
        raise RuntimeError(f"result code binding is stale or missing: {name}")
    expected = {
        "schema": "frothseg.lamella-refine-result-seal/v1",
        "result": name,
        "result_sha256": _sha256(path),
        "code_sha256": document["code_sha256"],
    }
    if not seal_path.exists():
        atomic_write_json(seal_path, expected)
    if json.loads(seal_path.read_text(encoding="utf-8")) != expected:
        raise RuntimeError(f"result seal is stale or tampered: {name}")
    return document


@contextmanager
def _exclusive_development_claim(output: Path):
    """Use an OS-released interprocess lock so a crash cannot strand the study."""

    descriptor = os.open(output / "development-evaluation.lock", os.O_CREAT | os.O_RDWR)
    locked = False
    try:
        if os.fstat(descriptor).st_size == 0:
            os.write(descriptor, b"0")
            os.fsync(descriptor)
        os.lseek(descriptor, 0, os.SEEK_SET)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
        yield
    except OSError as error:
        raise RuntimeError("development evaluation is already running") from error
    finally:
        if locked:
            try:
                os.lseek(descriptor, 0, os.SEEK_SET)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(descriptor)


def _run_development(output: Path, *, cellpose_loader: Callable) -> dict:
    output = StoragePolicy.production().validate_output(output)
    verify_sealed_surface(output)
    candidate, _ = _authenticated_candidate(output)
    canonical_comparator_bindings()
    _, working = verify_working_cache(output)
    field_manifest, fields = load_frozen_fields(output)
    if tuple(field_manifest.get("base_member_hashes", ())) != BASE_HASHES:
        raise RuntimeError("frozen N1 fields differ from the published members")
    indices = np.flatnonzero(working["splits"] == "validation")
    if len(indices) != 64:
        raise RuntimeError("development requires the exact 64 validation cases")
    surface = {name: value[indices] for name, value in working.items()}
    device = preflight_cuda(output)
    arms = _evaluate_surface(
        output,
        surface,
        fields["base_logits"][indices],
        device=device,
        cellpose_loader=cellpose_loader,
    )
    paired = build_paired_evaluation(arms, split="validation", output=output)
    admission = development_admission(paired)
    document = {
        "schema": "frothseg.lamella-refine-development-result/v1",
        "state": "passed" if admission["passed"] else "negative-development",
        "candidate": candidate,
        "comparators": canonical_comparator_bindings(),
        "admission": admission,
        "rows": {name: [dict(row) for row in paired.rows[name]] for name in paired.rows},
        "test_or_reserve_read": False,
    }
    if admission["passed"]:
        record_development_evidence(output, arms)
    return _write_result(output, DEVELOPMENT_RESULT, DEVELOPMENT_RESULT_SEAL, document)


def run_development(output: Path, *, cellpose_loader: Callable = _cellpose_loader) -> dict:
    """Run the one registered comparison and retain pass, null, or execution failure."""

    output = StoragePolicy.production().validate_output(output)
    existing = _load_existing_result(output, DEVELOPMENT_RESULT, DEVELOPMENT_RESULT_SEAL)
    if existing is not None:
        return existing
    candidate, _ = _authenticated_candidate(output)
    comparators = canonical_comparator_bindings()
    verify_sealed_surface(output)
    with _exclusive_development_claim(output):
        existing = _load_existing_result(output, DEVELOPMENT_RESULT, DEVELOPMENT_RESULT_SEAL)
        if existing is not None:
            return existing
        evidence_path = output / "development-admission.json"
        if evidence_path.exists():
            evidence = verify_development_evidence(output, candidate, comparators)
            return _write_result(
                output,
                DEVELOPMENT_RESULT,
                DEVELOPMENT_RESULT_SEAL,
                {
                    "schema": "frothseg.lamella-refine-development-result/v1",
                    "state": "passed",
                    "candidate": candidate,
                    "comparators": comparators,
                    "admission": evidence["admission"],
                    "rows": evidence["rows"],
                    "test_or_reserve_read": False,
                },
            )
        try:
            return _run_development(output, cellpose_loader=cellpose_loader)
        except Exception as error:
            if _load_existing_result(output, DEVELOPMENT_RESULT, DEVELOPMENT_RESULT_SEAL) is None:
                _write_result(
                    output,
                    DEVELOPMENT_RESULT,
                    DEVELOPMENT_RESULT_SEAL,
                    {
                        "schema": "frothseg.lamella-refine-development-result/v1",
                        "state": "negative-infrastructure",
                        "stage": "development-evaluation",
                        "error_class": type(error).__name__,
                        "error_message": str(error),
                        "test_or_reserve_read": False,
                    },
                )
            raise


def run_confirmation(
    output: Path,
    *,
    identity: Path,
    cellpose_loader: Callable = _cellpose_loader,
) -> dict:
    """Burn, open once, and evaluate all three arms on the same 256 cases."""

    output = StoragePolicy.production().validate_output(output)
    existing = _load_existing_result(output, CONFIRMATION_RESULT, CONFIRMATION_RESULT_SEAL)
    if existing is not None:
        return existing
    try:
        burn = burn_confirmation(output, identity=identity)
        arrays = guarded_open_confirmation(
            output,
            capability=burn.capability,
            identity=identity,
        )
        required = {
            "images",
            "labels",
            "sample_ids",
            "group_ids",
            "conditions",
            "appearance_indices",
        }
        if not required.issubset(arrays) or arrays["images"].shape != (256, 192, 192):
            raise RuntimeError("burned confirmation archive differs from the fixed input contract")
        # Fields are computed after burn from the frozen N1 release; no cache is persisted.
        base_logits, base_errors = _fresh_n1_fields(arrays["images"])
        device = preflight_cuda(output)
        arms = load_confirmation_models(
            output,
            capability=burn.capability,
            loader=lambda: _evaluate_surface(
                output,
                arrays,
                base_logits.astype(np.float32),
                device=device,
                base_errors=base_errors,
                cellpose_loader=cellpose_loader,
            ),
        )
        paired = build_paired_evaluation(arms, split="confirmation", output=output)
        admission = confirmation_admission(paired)
        access_receipt = verify_confirmation_access(output)
        document = {
            "schema": "frothseg.lamella-refine-confirmation-result/v1",
            "state": "admitted" if admission["passed"] else "negative-confirmation",
            "candidate": _authenticated_candidate(output)[0],
            "comparators": canonical_comparator_bindings(),
            "admission": admission,
            "rows": {name: [dict(row) for row in paired.rows[name]] for name in paired.rows},
            "surface_access": "spent-single-use",
            "surface": {
                "archive_sha256": _sha256(output / ARCHIVE_NAME),
                "spent_seal_sha256": _sha256(output / SEAL_NAME),
                "access_receipt_sha256": _sha256(output / "confirmation-g3.accessed.json"),
                "access_receipt": access_receipt,
            },
        }
        return _write_result(output, CONFIRMATION_RESULT, CONFIRMATION_RESULT_SEAL, document)
    except Exception as error:
        try:
            state = read_confirmation_state(output).get("state")
        except Exception:
            state = None
        if state == "spent" and not (output / CONFIRMATION_RESULT).exists():
            accessed = output / "confirmation-g3.accessed.json"
            _write_result(
                output,
                CONFIRMATION_RESULT,
                CONFIRMATION_RESULT_SEAL,
                {
                    "schema": "frothseg.lamella-refine-confirmation-result/v1",
                    "state": "negative-infrastructure",
                    "stage": "confirmation-post-burn",
                    "error_class": type(error).__name__,
                    "error_message": str(error),
                    "surface_access": "spent-access-claimed" if accessed.exists() else "spent-unopened",
                    "surface": {
                        "archive_sha256": _optional_sha256(output / ARCHIVE_NAME),
                        "spent_seal_sha256": _optional_sha256(output / SEAL_NAME),
                        "access_receipt_sha256": _sha256(accessed) if accessed.exists() else None,
                    },
                },
            )
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the frozen LamellaRefine candidate")
    subparsers = parser.add_subparsers(dest="command", required=True)
    development = subparsers.add_parser("development")
    development.add_argument("--output", type=Path, required=True)
    confirmation = subparsers.add_parser("confirmation")
    confirmation.add_argument("--output", type=Path, required=True)
    confirmation.add_argument("--identity", type=Path, required=True)
    args = parser.parse_args()
    result = (
        run_development(args.output)
        if args.command == "development"
        else run_confirmation(args.output, identity=args.identity)
    )
    print(json.dumps({"state": result["state"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
