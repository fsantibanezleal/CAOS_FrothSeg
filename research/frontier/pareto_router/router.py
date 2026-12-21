"""Deterministic multi-task ParetoRouter training, cross-fitting, and selection."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .features import ARM_NAMES

TARGET_NAMES = ("ap", "boundary_fscore", "d32_error", "bsd", "merges", "splits")
DEFAULT_SEEDS = (2027010801, 2027010802, 2027010803)


@dataclass(frozen=True)
class RouterConfig:
    hidden_width: int = 64
    epochs: int = 300
    learning_rate: float = 0.002
    weight_decay: float = 0.0001
    folds: int = 5
    seeds: tuple[int, ...] = DEFAULT_SEEDS

    def validate(self) -> RouterConfig:
        if self.hidden_width < 4 or self.epochs < 1 or self.learning_rate <= 0:
            raise ValueError("router training configuration is invalid")
        if self.folds < 2 or len(self.seeds) != 3 or len(set(self.seeds)) != 3:
            raise ValueError("router requires at least two folds and exactly three distinct seeds")
        return self


def group_folds(group_ids: Sequence[str], folds: int) -> np.ndarray:
    """Assign whole groups to deterministic hash folds without using IDs as features."""

    values = np.asarray([str(value) for value in group_ids])
    unique = sorted(set(values.tolist()))
    if folds < 2 or len(unique) < folds:
        raise ValueError("insufficient groups for the requested cross-fitting folds")
    ordered = sorted(
        unique,
        key=lambda group: (hashlib.sha256(group.encode()).digest(), group),
    )
    mapping = {group: rank % folds for rank, group in enumerate(ordered)}
    assignments = np.asarray([mapping[value] for value in values], np.int16)
    if set(assignments.tolist()) != set(range(folds)):
        raise RuntimeError("deterministic group assignment did not populate every fold")
    return assignments


def _standardize(
    train_features: np.ndarray,
    evaluation_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(train_features, axis=0)
    scale = np.std(train_features, axis=0)
    scale[scale < 1e-8] = 1.0
    return (train_features - mean) / scale, (evaluation_features - mean) / scale


def _standardize_targets(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(targets, axis=0)
    scale = np.std(targets, axis=0)
    scale[scale < 1e-8] = 1.0
    return (targets - mean) / scale, mean, scale


def _train_member(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    evaluation_features: np.ndarray,
    *,
    seed: int,
    config: RouterConfig,
) -> np.ndarray:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x, evaluation_x = _standardize(train_features, evaluation_features)
    flat_targets = train_targets.reshape(len(train_targets), -1)
    train_y, target_mean, target_scale = _standardize_targets(flat_targets)
    model = torch.nn.Sequential(
        torch.nn.Linear(train_x.shape[1], config.hidden_width),
        torch.nn.SiLU(),
        torch.nn.Linear(config.hidden_width, config.hidden_width),
        torch.nn.SiLU(),
        torch.nn.Linear(config.hidden_width, flat_targets.shape[1]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    x_tensor = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(train_y, dtype=torch.float32, device=device)
    for _ in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x_tensor)
        loss = torch.nn.functional.smooth_l1_loss(prediction, y_tensor)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        output = model(
            torch.as_tensor(evaluation_x, dtype=torch.float32, device=device)
        ).cpu().numpy()
    output = output * target_scale + target_mean
    return output.reshape(len(evaluation_features), len(ARM_NAMES), len(TARGET_NAMES))


def _utility(predicted: np.ndarray) -> np.ndarray:
    ap = predicted[..., 0]
    boundary = predicted[..., 1]
    d32 = np.maximum(predicted[..., 2], 0.0)
    bsd = np.maximum(predicted[..., 3], 0.0)
    merges = np.maximum(predicted[..., 4], 0.0)
    splits = np.maximum(predicted[..., 5], 0.0)
    return ap + 0.20 * boundary - 1.50 * d32 - 0.25 * bsd - 0.003 * merges - 0.03 * splits


def select_arm(
    member_predictions: np.ndarray,
    *,
    feature_valid: bool = True,
) -> tuple[int, dict]:
    """Select only on unanimous member choice; uncertainty and invalid input close to N1."""

    predictions = np.asarray(member_predictions, np.float64)
    expected = (3, len(ARM_NAMES), len(TARGET_NAMES))
    if not feature_valid or predictions.shape != expected or not np.isfinite(predictions).all():
        return 0, {"arm": ARM_NAMES[0], "failed_closed": True, "reason": "invalid-feature-or-output"}
    choices = np.argmax(_utility(predictions), axis=1)
    if len(set(choices.tolist())) != 1:
        return 0, {"arm": ARM_NAMES[0], "failed_closed": True, "reason": "ensemble-disagreement"}
    choice = int(choices[0])
    return choice, {
        "arm": ARM_NAMES[choice],
        "failed_closed": False,
        "member_choices": [ARM_NAMES[int(value)] for value in choices],
        "mean_predicted_metrics": np.mean(predictions, axis=0)[choice].tolist(),
    }


def cross_fit_router(
    features: np.ndarray,
    targets: np.ndarray,
    group_ids: Sequence[str],
    *,
    feature_valid: Sequence[bool] | None = None,
    config: RouterConfig = RouterConfig(),
) -> dict:
    """Return group-out-of-fold predictions and decisions for every retained case."""

    config.validate()
    features = np.asarray(features, np.float64)
    targets = np.asarray(targets, np.float64)
    if features.ndim != 2 or targets.shape != (
        len(features),
        len(ARM_NAMES),
        len(TARGET_NAMES),
    ):
        raise ValueError("features or target tensor violates the ParetoRouter contract")
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError("training features and targets must be finite")
    validity = np.asarray(feature_valid if feature_valid is not None else [True] * len(features), bool)
    if validity.shape != (len(features),):
        raise ValueError("feature-validity vector differs from the case count")
    assignments = group_folds(group_ids, config.folds)
    out = np.full((len(features), len(config.seeds), len(ARM_NAMES), len(TARGET_NAMES)), np.nan)
    audit = []
    for fold in sorted(set(assignments.tolist())):
        evaluation = assignments == fold
        training = ~evaluation
        train_groups = set(np.asarray(group_ids)[training].tolist())
        evaluation_groups = set(np.asarray(group_ids)[evaluation].tolist())
        if train_groups & evaluation_groups:
            raise RuntimeError("group leakage detected in router cross-fitting")
        for member, seed in enumerate(config.seeds):
            out[evaluation, member] = _train_member(
                features[training],
                targets[training],
                features[evaluation],
                seed=seed,
                config=config,
            )
        audit.append(
            {
                "fold": int(fold),
                "training_groups": sorted(str(value) for value in train_groups),
                "evaluation_groups": sorted(str(value) for value in evaluation_groups),
                "overlap": [],
            }
        )
    if not np.isfinite(out).all():
        raise RuntimeError("cross-fitting did not produce one prediction for every case")
    selected, decisions = [], []
    for index in range(len(features)):
        arm, decision = select_arm(out[index], feature_valid=bool(validity[index]))
        selected.append(arm)
        decisions.append(decision)
    return {
        "selected_arm_indices": np.asarray(selected, np.int8),
        "member_predictions": out,
        "decisions": decisions,
        "fold_assignments": assignments,
        "fold_audit": audit,
        "config": {
            "hidden_width": config.hidden_width,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "folds": config.folds,
            "seeds": list(config.seeds),
        },
    }
