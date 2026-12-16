"""Train and development-gate the pre-registered RadialLamella candidate.

The entrypoint never selects on or reads the synthetic test, real-adjacent surfaces, or a
reserve. A separate confirmation program must be written only after this development gate
passes and must atomically spend the pre-registered ``l2`` slice.

Example:

    python -m research.frontier.radial_lamella.experiment --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "data-pipeline"
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from fslab.learning.data_cache import load_cache, select_split  # noqa: E402
from fslab.learning.evaluate_ensemble import _combine  # noqa: E402
from fslab.learning.multitask_models import (  # noqa: E402
    build_model as build_accepted_model,
    probabilities_to_instances,
)
from fslab.learning.train_multitask import _evaluate, _probabilities  # noqa: E402

from .radial import (  # noqa: E402
    DEFAULT_MAX_RADIUS,
    DEFAULT_N_RAYS,
    build_model,
    decode_instances,
    radial_targets,
)

PREREGISTRATION = Path(__file__).with_name("PREREGISTRATION.md")
SEEDS = (20260725, 20260726, 20260727)
BASELINE_VALIDATION_AP = 0.524
DEVELOPMENT_MARGIN = 0.03744
BASELINE_MEMBER_DIRS = tuple(
    ROOT / "models" / "lamellastar-v1" / "members" / f"seed-{seed}" for seed in SEEDS
)
_TARGET_BANK: dict[tuple[str, str, int, float], object] = {}


@dataclass(frozen=True)
class Config:
    seed: int
    epochs: int = 120
    learning_rate: float = 8e-4
    base_channels: int = 24
    batch_size: int = 8
    n_rays: int = DEFAULT_N_RAYS
    max_radius: float = DEFAULT_MAX_RADIUS
    device: str = "cuda"


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False


def _target_tensor(labels: np.ndarray, *, n_rays: int, max_radius: float):
    import torch

    values = np.stack([radial_targets(row, n_rays=n_rays, max_radius=max_radius) for row in labels])
    return torch.from_numpy(values)


def _cached_target_tensor(
    cache_path: Path,
    split: str,
    labels: np.ndarray,
    *,
    n_rays: int,
    max_radius: float,
):
    """Build the large radial target bank once per process and reuse it across seeds."""
    key = (str(cache_path.resolve()), split, n_rays, max_radius)
    if key not in _TARGET_BANK:
        _TARGET_BANK[key] = _target_tensor(labels, n_rays=n_rays, max_radius=max_radius)
    return _TARGET_BANK[key]


def _loss(logits, truth):
    import torch
    from torch.nn import functional as functional

    foreground = functional.binary_cross_entropy_with_logits(logits[:, 0], truth[:, 0])
    foreground_probability = torch.sigmoid(logits[:, 0])
    dice = (
        1.0
        - (
            (2.0 * (foreground_probability * truth[:, 0]).sum((1, 2)) + 1.0)
            / (foreground_probability.sum((1, 2)) + truth[:, 0].sum((1, 2)) + 1.0)
        ).mean()
    )
    boundary_raw = functional.binary_cross_entropy_with_logits(logits[:, 1], truth[:, 1], reduction="none")
    boundary = (boundary_raw * (1.0 + 4.0 * truth[:, 1])).mean()
    center_raw = functional.binary_cross_entropy_with_logits(logits[:, 2], truth[:, 2], reduction="none")
    center = (center_raw * (1.0 + 8.0 * truth[:, 2])).mean()
    radial_mask = (truth[:, 2:3] >= 0.05).expand_as(truth[:, 3:])
    predicted_rays = torch.sigmoid(logits[:, 3:])
    radial = functional.smooth_l1_loss(predicted_rays[radial_mask], truth[:, 3:][radial_mask])
    return foreground + dice + boundary + center + 2.0 * radial


def _atomic_torch_save(document: dict, path: Path) -> None:
    import torch

    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(document, temporary)
    os.replace(temporary, path)


def train_member(
    config: Config,
    cache_path: Path,
    output: Path,
    *,
    resume: bool,
) -> dict:
    """Train one seed and preserve an epoch-granular recovery checkpoint."""
    import torch

    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; CPU fallback is forbidden")
    _seed_everything(config.seed)
    cache = load_cache(cache_path)
    train_cache = select_split(cache, "train")
    validation_cache = select_split(cache, "validation")
    train_images = torch.from_numpy(train_cache["images"].astype(np.float32)[:, None] / 255.0)
    validation_images = torch.from_numpy(validation_cache["images"].astype(np.float32)[:, None] / 255.0)
    train_truth = _cached_target_tensor(
        cache_path,
        "train",
        train_cache["labels"],
        n_rays=config.n_rays,
        max_radius=config.max_radius,
    )
    validation_truth = _cached_target_tensor(
        cache_path,
        "validation",
        validation_cache["labels"],
        n_rays=config.n_rays,
        max_radius=config.max_radius,
    )
    device = torch.device(config.device)
    model = build_model(base_channels=config.base_channels, n_rays=config.n_rays).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    best_path = output / "best.pt"
    history: list[dict] = []
    start_epoch = 0
    best_loss = float("inf")
    if resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["config"] != asdict(config):
            raise RuntimeError("recovery checkpoint configuration does not match the requested run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
        history = checkpoint["history"]
        start_epoch = int(checkpoint["epoch"]) + 1
        best_loss = min((row["validation_loss"] for row in history), default=float("inf"))

    started = time.perf_counter()
    for epoch in range(start_epoch, config.epochs):
        model.train()
        order = np.random.default_rng(config.seed + epoch).permutation(len(train_images))
        train_losses = []
        for start in range(0, len(order), config.batch_size):
            indices = order[start : start + config.batch_size]
            image = train_images[indices].to(device)
            truth = train_truth[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model(image), truth)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        validation_losses = []
        with torch.inference_mode():
            for start in range(0, len(validation_images), config.batch_size):
                image = validation_images[start : start + config.batch_size].to(device)
                truth = validation_truth[start : start + config.batch_size].to(device)
                validation_losses.append(float(_loss(model(image), truth)))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "validation_loss": float(np.mean(validation_losses)),
        }
        history.append(row)
        checkpoint = {
            "config": asdict(config),
            "epoch": epoch,
            "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "history": history,
        }
        _atomic_torch_save(checkpoint, checkpoint_path)
        if row["validation_loss"] < best_loss:
            best_loss = row["validation_loss"]
            _atomic_torch_save(checkpoint, best_path)

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    weights_path = output / "weights.npz"
    np.savez_compressed(
        weights_path,
        **{key: value.detach().cpu().numpy() for key, value in model.state_dict().items()},
    )
    report = {
        "schema": "frothseg.radial-lamella-member/v1",
        "config": asdict(config),
        "best_epoch": int(best["epoch"]),
        "best_validation_loss": float(best_loss),
        "history": history,
        "weights": {
            "path": weights_path.name,
            "bytes": weights_path.stat().st_size,
            "sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        },
        "duration_seconds": round(time.perf_counter() - started, 3),
    }
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _load_radial_member(path: Path, *, device):
    import torch

    report = json.loads((path / "run.json").read_text(encoding="utf-8"))
    config = report["config"]
    weights = path / report["weights"]["path"]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != report["weights"]["sha256"]:
        raise RuntimeError(f"radial member checksum mismatch: {path}")
    model = build_model(base_channels=config["base_channels"], n_rays=config["n_rays"])
    archive = np.load(weights)
    model.load_state_dict({key: torch.from_numpy(archive[key]) for key in archive.files})
    return model.to(device).eval()


def _calibrate(probabilities: np.ndarray, cache_split: dict) -> dict:
    from fslab.science.segment import mask_ap

    _, indices = np.unique(cache_split["group_ids"], return_index=True)
    best = {"mean_ap": -1.0}
    for foreground_threshold in (0.4, 0.5, 0.6):
        for boundary_threshold in (0.5, 0.65):
            for center_threshold in (0.10, 0.15, 0.20):
                for min_distance in (2, 3):
                    for nms_threshold in (0.3, 0.5):
                        values = []
                        for index in indices:
                            labels = decode_instances(
                                probabilities[index],
                                foreground_threshold=foreground_threshold,
                                boundary_threshold=boundary_threshold,
                                center_threshold=center_threshold,
                                min_distance=min_distance,
                                nms_threshold=nms_threshold,
                            )
                            values.append(mask_ap(labels, cache_split["labels"][index])["ap"])
                        mean_ap = float(np.mean(values))
                        if mean_ap > best["mean_ap"]:
                            best = {
                                "split": "calibration",
                                "n_groups": int(len(indices)),
                                "mean_ap": mean_ap,
                                "foreground_threshold": foreground_threshold,
                                "boundary_threshold": boundary_threshold,
                                "center_threshold": center_threshold,
                                "min_distance": min_distance,
                                "nms_threshold": nms_threshold,
                            }
    return best


def _evaluate_radial(probabilities: np.ndarray, cache_split: dict, calibration: dict) -> dict:
    from fslab.science.segment import full_instance_metrics, summarize_metric_rows

    rows = []
    arguments = {
        key: value for key, value in calibration.items() if key not in {"split", "n_groups", "mean_ap"}
    }
    for index, probability in enumerate(probabilities):
        labels = decode_instances(probability, **arguments)
        rows.append(
            {
                "sample_id": str(cache_split["sample_ids"][index]),
                "condition_id": str(cache_split["conditions"][index]),
                "group_id": str(cache_split["group_ids"][index]),
                **full_instance_metrics(labels, cache_split["labels"][index]),
            }
        )
    return summarize_metric_rows(rows, split="validation")


def _condition_means(evaluation: dict, field: str) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for row in evaluation["cases"]:
        values.setdefault(row["condition_id"], []).append(float(row[field]))
    return {key: float(np.mean(rows)) for key, rows in values.items()}


def _published_baseline(cache: dict, *, device) -> dict:
    import torch

    validation_cache = select_split(cache, "validation")
    validation_images = torch.from_numpy(validation_cache["images"].astype(np.float32)[:, None] / 255.0)
    validation_probabilities = []
    for member_dir in BASELINE_MEMBER_DIRS:
        archive = np.load(member_dir / "weights.npz")
        model = build_accepted_model("lamellastar", 24)
        model.load_state_dict({key: torch.from_numpy(archive[key]) for key in archive.files})
        model = model.to(device).eval()
        validation_probabilities.append(_probabilities(model, validation_images, device=device, batch_size=8))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    calibration = json.loads((ROOT / "models/lamellastar-v1/run.json").read_text(encoding="utf-8"))[
        "calibration"
    ]
    evaluation = _evaluate(
        _combine(validation_probabilities, "logit-mean"),
        validation_cache,
        calibration,
        split="validation",
        decode=probabilities_to_instances,
    )
    return {"calibration": calibration, "evaluation": evaluation}


def smoke(cache_path: Path, output: Path, *, device_name: str) -> dict:
    """Exercise target, forward, loss, optimizer, checksum, and decode on two train rows."""
    import torch

    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; CPU fallback is forbidden")
    device = torch.device(device_name)
    cache = load_cache(cache_path)
    train_cache = select_split(cache, "train")
    images = torch.from_numpy(train_cache["images"][:2].astype(np.float32)[:, None] / 255.0)
    truth = _target_tensor(train_cache["labels"][:2], n_rays=DEFAULT_N_RAYS, max_radius=DEFAULT_MAX_RADIUS)
    model = build_model(base_channels=4, n_rays=DEFAULT_N_RAYS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(images.to(device))
    loss = _loss(logits, truth.to(device))
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(images[:1].to(device))).cpu().numpy()[0]
    decoded = decode_instances(probabilities)
    output.mkdir(parents=True, exist_ok=True)
    weights_path = output / "smoke-weights.npz"
    np.savez_compressed(
        weights_path,
        **{key: value.detach().cpu().numpy() for key, value in model.state_dict().items()},
    )
    report = {
        "schema": "frothseg.radial-lamella-smoke/v1",
        "samples": 2,
        "loss": float(loss.detach()),
        "output_shape": list(logits.shape),
        "decoded_instances": int(decoded.max()),
        "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        "surface": "first two training samples only",
        "reserve_read": False,
        "device": str(device),
    }
    (output / "smoke.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run(args: argparse.Namespace) -> dict:
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; CPU fallback is forbidden")
    device = torch.device(args.device)
    cache = load_cache(args.cache)
    calibration_cache = select_split(cache, "calibration")
    validation_cache = select_split(cache, "validation")
    member_dirs = []
    for seed in args.seeds:
        member_dir = args.output / f"seed-{seed}"
        train_member(
            Config(
                seed=seed,
                epochs=args.epochs,
                base_channels=args.base_channels,
                batch_size=args.batch_size,
                device=args.device,
            ),
            args.cache,
            member_dir,
            resume=not args.no_resume,
        )
        member_dirs.append(member_dir)

    calibration_images = torch.from_numpy(calibration_cache["images"].astype(np.float32)[:, None] / 255.0)
    validation_images = torch.from_numpy(validation_cache["images"].astype(np.float32)[:, None] / 255.0)
    calibration_members = []
    validation_members = []
    for member_dir in member_dirs:
        model = _load_radial_member(member_dir, device=device)
        calibration_members.append(_probabilities(model, calibration_images, device=device, batch_size=8))
        validation_members.append(_probabilities(model, validation_images, device=device, batch_size=8))
        del model
    radial_calibration_probabilities = _combine(calibration_members, "logit-mean")
    radial_validation_probabilities = _combine(validation_members, "logit-mean")
    calibration = _calibrate(radial_calibration_probabilities, calibration_cache)
    evaluation = _evaluate_radial(radial_validation_probabilities, validation_cache, calibration)
    baseline = _published_baseline(cache, device=device)

    candidate_ap_by_condition = _condition_means(evaluation, "ap")
    baseline_ap_by_condition = _condition_means(baseline["evaluation"], "ap")
    condition_deltas = {
        key: candidate_ap_by_condition[key] - baseline_ap_by_condition[key]
        for key in sorted(candidate_ap_by_condition)
    }
    candidate_merges = _condition_means(evaluation, "merges")
    baseline_merges = _condition_means(baseline["evaluation"], "merges")
    candidate_splits = _condition_means(evaluation, "splits")
    baseline_splits = _condition_means(baseline["evaluation"], "splits")
    baseline_mean_ap = float(baseline["evaluation"]["mean_ap"])
    clauses = {
        "mean_ap_margin": float(evaluation["mean_ap"]) - baseline_mean_ap > DEVELOPMENT_MARGIN,
        "fine_froth_merges": candidate_merges["fine-froth"] < baseline_merges["fine-froth"],
        "coarse_froth_splits": candidate_splits["coarse-froth"] < baseline_splits["coarse-froth"],
        "no_condition_loses_over_0_05": min(condition_deltas.values()) >= -0.05,
    }
    report = {
        "schema": "frothseg.radial-lamella-development/v1",
        "method": "N2 RadialLamella",
        "preregistration": {
            "path": str(PREREGISTRATION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": hashlib.sha256(PREREGISTRATION.read_bytes()).hexdigest(),
        },
        "surface": "already-observed validation; no test, real-adjacent, or reserve read",
        "members": [str(path.relative_to(args.output)).replace("\\", "/") for path in member_dirs],
        "calibration": calibration,
        "candidate": evaluation,
        "published_n1_reproduction": baseline,
        "development_gate": {
            "required_margin": DEVELOPMENT_MARGIN,
            "candidate_mean_ap": float(evaluation["mean_ap"]),
            "baseline_mean_ap": baseline_mean_ap,
            "delta_mean_ap": float(evaluation["mean_ap"]) - baseline_mean_ap,
            "condition_ap_deltas": condition_deltas,
            "fine_froth_merges": {
                "candidate": candidate_merges["fine-froth"],
                "baseline": baseline_merges["fine-froth"],
            },
            "coarse_froth_splits": {
                "candidate": candidate_splits["coarse-froth"],
                "baseline": baseline_splits["coarse-froth"],
            },
            "clauses": clauses,
            "passed": all(clauses.values()),
        },
        "reserve_read": False,
        "verdict": "eligible-for-separate-confirmation" if all(clauses.values()) else "null-development",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU smoke only",
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "development.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache/learned-v2-192.npz")
    training_root = Path(os.environ.get("CAOS_TRAINING_ROOT", "E:/_Training/CAOS_FrothSeg"))
    parser.add_argument("--output", type=Path, default=training_root / "frothseg-radial-lamella")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run one optimizer step on two training samples; never evaluates a gate",
    )
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(smoke(args.cache, args.output, device_name=args.device), indent=2))
        return 0
    report = run(args)
    print(json.dumps({"verdict": report["verdict"], "gate": report["development_gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
