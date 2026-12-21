"""Constraint-oracle distillation with group-out-of-fold inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from research.frontier.lamella_refine.admission import aggregate_rows
from research.frontier.pareto_router.features import ARM_NAMES
from research.frontier.pareto_router.router import group_folds


DEFAULT_SEEDS = (2027010901, 2027010902, 2027010903)


@dataclass(frozen=True)
class DistillerConfig:
    hidden_width: int = 64
    epochs: int = 300
    learning_rate: float = 0.002
    weight_decay: float = 0.0001
    folds: int = 5
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    d32_training_factor: float = 0.95
    fine_merge_training_margin: float = 1.5
    coarse_split_training_margin: float = 0.0
    fine_loss_weight: float = 0.5
    fine_probability_threshold: float = 0.5

    def validate(self) -> DistillerConfig:
        if self.hidden_width != 64 or self.epochs != 300:
            raise ValueError("N9 architecture differs from the frozen contract")
        if self.learning_rate != 0.002 or self.weight_decay != 0.0001:
            raise ValueError("N9 optimizer differs from the frozen contract")
        if self.folds != 5 or self.seeds != DEFAULT_SEEDS:
            raise ValueError("N9 folds or seeds differ from the frozen contract")
        if (
            self.d32_training_factor != 0.95
            or self.fine_merge_training_margin != 1.5
            or self.coarse_split_training_margin != 0.0
            or self.fine_loss_weight != 0.5
            or self.fine_probability_threshold != 0.5
        ):
            raise ValueError("N9 constraint margins differ from the frozen contract")
        return self

    def as_dict(self) -> dict:
        return {
            "hidden_width": self.hidden_width,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "folds": self.folds,
            "seeds": list(self.seeds),
            "d32_training_factor": self.d32_training_factor,
            "fine_merge_training_margin": self.fine_merge_training_margin,
            "coarse_split_training_margin": self.coarse_split_training_margin,
            "fine_loss_weight": self.fine_loss_weight,
            "fine_probability_threshold": self.fine_probability_threshold,
        }


def _summary(rows: Sequence[Mapping]) -> dict:
    value = aggregate_rows(rows, split="n9-oracle-training")
    value.pop("rows")
    return value


def constraint_oracle(
    indices: Sequence[int],
    arm_rows: Mapping[str, Sequence[Mapping]],
    *,
    config: DistillerConfig = DistillerConfig(),
) -> np.ndarray:
    """Return the AP-maximizing feasible arm labels on training rows only."""

    config.validate()
    indices = np.asarray(indices, np.int64)
    if set(arm_rows) != set(ARM_NAMES) or len(indices) < 16:
        raise ValueError("N9 oracle requires all three arms and a complete training fold")
    local = {name: [arm_rows[name][int(index)] for index in indices] for name in ARM_NAMES}
    if any(len(arm_rows[name]) <= int(np.max(indices)) for name in ARM_NAMES):
        raise ValueError("N9 oracle indices exceed retained arm evidence")
    comparators = {name: _summary(local[name]) for name in ("n1", "cellpose_sam")}
    count, arm_count = len(indices), len(ARM_NAMES)
    matrix: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []
    for case in range(count):
        row = np.zeros(count * arm_count)
        row[case * arm_count : (case + 1) * arm_count] = 1.0
        matrix.append(row)
        lower.append(1.0)
        upper.append(1.0)

    def add(metric: str, *, minimum: float | None = None, maximum: float | None = None, subset: Sequence[int]) -> None:
        subset = list(subset)
        if not subset:
            raise ValueError("N9 constraint subset is empty")
        row = np.zeros(count * arm_count)
        for case in subset:
            for arm, name in enumerate(ARM_NAMES):
                row[case * arm_count + arm] = float(local[name][case][metric]) / len(subset)
        matrix.append(row)
        lower.append(-np.inf if minimum is None else minimum)
        upper.append(np.inf if maximum is None else maximum)

    all_cases = range(count)
    add(
        "boundary_fscore",
        minimum=max(comparators[name]["mean_exact_boundary_fscore"] for name in comparators),
        subset=all_cases,
    )
    add(
        "d32_relative_error",
        maximum=config.d32_training_factor
        * min(comparators[name]["mean_d32_relative_error"] for name in comparators),
        subset=all_cases,
    )
    add(
        "bsd_wasserstein",
        maximum=min(comparators[name]["mean_bsd_wasserstein"] for name in comparators),
        subset=all_cases,
    )
    for condition in sorted(comparators["n1"]["condition_mean_ap"]):
        subset = [case for case in all_cases if local["n1"][case]["condition_id"] == condition]
        floor = max(comparators[name]["condition_mean_ap"][condition] for name in comparators) - 0.05
        add("ap", minimum=floor, subset=subset)
    fine = [case for case in all_cases if local["n1"][case]["condition_id"] == "fine-froth"]
    coarse = [case for case in all_cases if local["n1"][case]["condition_id"] == "coarse-froth"]
    add(
        "merges",
        maximum=min(comparators[name]["fine_froth_mean_merges"] for name in comparators)
        - config.fine_merge_training_margin,
        subset=fine,
    )
    add(
        "splits",
        maximum=min(comparators[name]["coarse_froth_mean_splits"] for name in comparators)
        - config.coarse_split_training_margin,
        subset=coarse,
    )
    objective = -np.asarray(
        [float(local[name][case]["ap"]) for case in range(count) for name in ARM_NAMES]
    )
    result = milp(
        objective,
        integrality=np.ones(count * arm_count),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.stack(matrix), np.asarray(lower), np.asarray(upper)),
    )
    if not result.success:
        raise RuntimeError(f"N9 training-fold constraint oracle is infeasible: {result.message}")
    return np.asarray(
        [np.argmax(result.x[case * arm_count : (case + 1) * arm_count]) for case in range(count)],
        np.int8,
    )


def _train_member(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    train_fine: np.ndarray,
    evaluation_features: np.ndarray,
    *,
    seed: int,
    config: DistillerConfig,
) -> np.ndarray:
    import torch

    mean = train_features.mean(axis=0)
    scale = train_features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    train_x = (train_features - mean) / scale
    evaluation_x = (evaluation_features - mean) / scale
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.nn.Sequential(
        torch.nn.Linear(train_x.shape[1], config.hidden_width),
        torch.nn.SiLU(),
        torch.nn.Linear(config.hidden_width, config.hidden_width),
        torch.nn.SiLU(),
        torch.nn.Linear(config.hidden_width, len(ARM_NAMES) + 1),
    ).to(device)
    counts = np.bincount(train_labels, minlength=len(ARM_NAMES)).astype(np.float64)
    weights = len(train_labels) / (len(ARM_NAMES) * np.maximum(counts, 1.0))
    positive = float(np.sum(train_fine))
    pos_weight = (len(train_fine) - positive) / max(positive, 1.0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    x = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    y = torch.as_tensor(train_labels, dtype=torch.long, device=device)
    fine = torch.as_tensor(train_fine, dtype=torch.float32, device=device)
    weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
    positive_weight = torch.as_tensor([pos_weight], dtype=torch.float32, device=device)
    for _ in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        output = model(x)
        loss = torch.nn.functional.cross_entropy(output[:, : len(ARM_NAMES)], y, weight=weight)
        loss += config.fine_loss_weight * torch.nn.functional.binary_cross_entropy_with_logits(
            output[:, len(ARM_NAMES)], fine, pos_weight=positive_weight
        )
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        output = model(torch.as_tensor(evaluation_x, dtype=torch.float32, device=device))
        choices = output[:, : len(ARM_NAMES)].argmax(1).cpu().numpy()
        fine_probability = output[:, len(ARM_NAMES)].sigmoid().cpu().numpy()
    return np.column_stack((choices, fine_probability))


def choose_arm(member_outputs: np.ndarray, *, feature_valid: bool = True) -> tuple[int, dict]:
    """Apply the frozen unanimity and fine-risk rules without truth or metadata."""

    outputs = np.asarray(member_outputs, np.float64)
    if (
        not feature_valid
        or outputs.shape != (3, 2)
        or not np.isfinite(outputs).all()
        or np.any(outputs[:, 0] < 0)
        or np.any(outputs[:, 0] >= len(ARM_NAMES))
    ):
        return 0, {"arm": ARM_NAMES[0], "failed_closed": True, "reason": "invalid-feature-or-output"}
    choices = outputs[:, 0].astype(np.int8)
    fine_probabilities = outputs[:, 1]
    if np.all(fine_probabilities >= 0.5):
        return 1, {
            "arm": ARM_NAMES[1],
            "failed_closed": False,
            "reason": "unanimous-fine-risk-override",
            "member_choices": [ARM_NAMES[int(value)] for value in choices],
            "fine_probabilities": fine_probabilities.tolist(),
        }
    if not np.all(choices == choices[0]):
        return 0, {"arm": ARM_NAMES[0], "failed_closed": True, "reason": "ensemble-disagreement"}
    choice = int(choices[0])
    return choice, {
        "arm": ARM_NAMES[choice],
        "failed_closed": False,
        "reason": "unanimous-distilled-arm",
        "member_choices": [ARM_NAMES[choice]] * 3,
        "fine_probabilities": fine_probabilities.tolist(),
    }


def cross_fit_distiller(
    features: np.ndarray,
    arm_rows: Mapping[str, Sequence[Mapping]],
    group_ids: Sequence[str],
    conditions: Sequence[str],
    *,
    feature_valid: Sequence[bool],
    config: DistillerConfig = DistillerConfig(),
) -> dict:
    config.validate()
    features = np.asarray(features, np.float64)
    valid = np.asarray(feature_valid, bool)
    conditions = np.asarray(conditions)
    if features.ndim != 2 or valid.shape != (len(features),) or conditions.shape != (len(features),):
        raise ValueError("N9 cross-fit input contract is invalid")
    if not np.isfinite(features).all() or any(len(arm_rows[name]) != len(features) for name in ARM_NAMES):
        raise ValueError("N9 cross-fit evidence is incomplete")
    assignments = group_folds(group_ids, config.folds)
    outputs = np.full((len(features), len(config.seeds), 2), np.nan)
    audit = []
    for fold in range(config.folds):
        evaluation = assignments == fold
        training = ~evaluation
        train_groups = set(np.asarray(group_ids)[training].tolist())
        evaluation_groups = set(np.asarray(group_ids)[evaluation].tolist())
        if train_groups & evaluation_groups:
            raise RuntimeError("N9 group leakage detected")
        labels = constraint_oracle(np.flatnonzero(training), arm_rows, config=config)
        fine = (conditions[training] == "fine-froth").astype(np.float32)
        for member, seed in enumerate(config.seeds):
            outputs[evaluation, member] = _train_member(
                features[training], labels, fine, features[evaluation], seed=seed, config=config
            )
        audit.append(
            {
                "fold": fold,
                "training_groups": sorted(str(value) for value in train_groups),
                "evaluation_groups": sorted(str(value) for value in evaluation_groups),
                "overlap": [],
                "oracle_allocation": np.bincount(labels, minlength=len(ARM_NAMES)).tolist(),
            }
        )
    if not np.isfinite(outputs).all():
        raise RuntimeError("N9 did not produce outputs for every out-of-fold case")
    selected, decisions = [], []
    for index in range(len(features)):
        arm, decision = choose_arm(outputs[index], feature_valid=bool(valid[index]))
        selected.append(arm)
        decisions.append(decision)
    return {
        "selected_arm_indices": np.asarray(selected, np.int8),
        "member_outputs": outputs,
        "decisions": decisions,
        "fold_assignments": assignments,
        "fold_audit": audit,
        "config": config.as_dict(),
    }

