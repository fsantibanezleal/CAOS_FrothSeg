"""Freeze and verify the full-working ConstraintDistill inference members."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path

import numpy as np

from research.frontier.pareto_router.features import ARM_NAMES, FEATURE_NAMES, extract_features
from research.frontier.pareto_router.working import decode_arms, verify_working_arms

from .distiller import DistillerConfig, choose_arm, constraint_oracle
from .mechanism import authorize_protected_design

IDENTITY_NAME = "candidate-identity.json"
IDENTITY_SEAL = "candidate-identity.seal.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _network(feature_count: int, config: DistillerConfig):
    import torch

    return torch.nn.Sequential(
        torch.nn.Linear(feature_count, config.hidden_width),
        torch.nn.SiLU(),
        torch.nn.Linear(config.hidden_width, config.hidden_width),
        torch.nn.SiLU(),
        torch.nn.Linear(config.hidden_width, len(ARM_NAMES) + 1),
    )


def _training_matrix(n8_output: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    _, arrays = verify_working_arms(n8_output)
    arms = decode_arms(arrays)
    report = json.loads((n8_output / "mechanism-result.json").read_text(encoding="utf-8"))
    arm_rows = report.get("arm_rows") or {}
    if set(arm_rows) != set(ARM_NAMES) or any(len(arm_rows[name]) != 320 for name in ARM_NAMES):
        raise RuntimeError("N9 full-working freeze requires the complete frozen-arm evidence")
    features = []
    for index in range(320):
        case = {name: arms[name][index] for name in ARM_NAMES}
        if any(isinstance(value, BaseException) for value in case.values()):
            raise RuntimeError("N9 full-working freeze refuses a failed required arm")
        features.append(extract_features(arrays["images"][index], case))
    labels = constraint_oracle(np.arange(320), arm_rows)
    fine = (arrays["conditions"] == "fine-froth").astype(np.float32)
    return np.asarray(features, np.float64), labels, fine, arm_rows


def _train_checkpoint(
    features: np.ndarray,
    labels: np.ndarray,
    fine: np.ndarray,
    *,
    seed: int,
    path: Path,
    config: DistillerConfig,
) -> None:
    import torch

    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    normalized = (features - mean) / scale
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _network(features.shape[1], config).to(device)
    counts = np.bincount(labels, minlength=len(ARM_NAMES)).astype(np.float64)
    weights = len(labels) / (len(ARM_NAMES) * np.maximum(counts, 1.0))
    positive = float(np.sum(fine))
    pos_weight = (len(fine) - positive) / max(positive, 1.0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    x = torch.as_tensor(normalized, dtype=torch.float32, device=device)
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    fine_tensor = torch.as_tensor(fine, dtype=torch.float32, device=device)
    class_weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
    positive_weight = torch.as_tensor([pos_weight], dtype=torch.float32, device=device)
    for _ in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        output = model(x)
        loss = torch.nn.functional.cross_entropy(
            output[:, : len(ARM_NAMES)], y, weight=class_weights
        )
        loss += config.fine_loss_weight * torch.nn.functional.binary_cross_entropy_with_logits(
            output[:, len(ARM_NAMES)], fine_tensor, pos_weight=positive_weight
        )
        loss.backward()
        optimizer.step()
    payload = {
        "schema": "frothseg.constraint-distill-checkpoint/v1",
        "seed": seed,
        "config": config.as_dict(),
        "feature_schema": list(FEATURE_NAMES),
        "mean": torch.as_tensor(mean, dtype=torch.float64),
        "scale": torch.as_tensor(scale, dtype=torch.float64),
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def freeze_members(output: Path, n8_output: Path) -> dict:
    """Train once on all working cases and seal the inference identity before surfaces exist."""

    output = Path(output).resolve()
    root = os.environ.get("CAOS_TRAINING_ROOT")
    if not root or output != Path(root).resolve() / "n9-constraint-distill":
        raise RuntimeError("N9 checkpoints must live at $CAOS_TRAINING_ROOT/n9-constraint-distill")
    authorize_protected_design(output, n8_output)
    identity_path, seal_path = output / IDENTITY_NAME, output / IDENTITY_SEAL
    if identity_path.exists() or seal_path.exists():
        return verify_identity(output, n8_output)
    if any(output.glob("member-*.pt")):
        raise RuntimeError("partial N9 checkpoint state already exists")
    features, labels, fine, _ = _training_matrix(n8_output)
    config = DistillerConfig()
    checkpoints = []
    for seed in config.seeds:
        path = output / f"member-{seed}.pt"
        _train_checkpoint(features, labels, fine, seed=seed, path=path, config=config)
        checkpoints.append(
            {"seed": seed, "path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
        )
    source = output / "mechanism-result.json"
    code = Path(__file__).resolve()
    identity = {
        "schema": "frothseg.constraint-distill-candidate-identity/v1",
        "candidate": "ConstraintDistill",
        "config": config.as_dict(),
        "feature_schema": list(FEATURE_NAMES),
        "working_case_count": 320,
        "training_allocation": {
            name: int(np.sum(labels == index)) for index, name in enumerate(ARM_NAMES)
        },
        "fine_training_cases": int(np.sum(fine)),
        "feature_matrix_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
        "oracle_labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
        "mechanism_report_sha256": _sha256(source),
        "protected_model_code_sha256": _sha256(code),
        "checkpoints": checkpoints,
        "protected_surface_created": False,
    }
    _atomic_json(identity_path, identity)
    _atomic_json(seal_path, {"identity_sha256": _sha256(identity_path)})
    return verify_identity(output, n8_output)


def verify_identity(output: Path, n8_output: Path) -> dict:
    import torch

    output = Path(output)
    identity_path, seal_path = output / IDENTITY_NAME, output / IDENTITY_SEAL
    if not identity_path.is_file() or not seal_path.is_file():
        raise RuntimeError("N9 candidate identity is missing")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("identity_sha256") != _sha256(identity_path):
        raise RuntimeError("N9 candidate identity digest mismatch")
    authorize_protected_design(output, n8_output)
    features, labels, fine, _ = _training_matrix(n8_output)
    expected = {
        "schema": "frothseg.constraint-distill-candidate-identity/v1",
        "candidate": "ConstraintDistill",
        "config": DistillerConfig().as_dict(),
        "feature_schema": list(FEATURE_NAMES),
        "working_case_count": 320,
        "training_allocation": {
            name: int(np.sum(labels == index)) for index, name in enumerate(ARM_NAMES)
        },
        "fine_training_cases": int(np.sum(fine)),
        "feature_matrix_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
        "oracle_labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
        "mechanism_report_sha256": _sha256(output / "mechanism-result.json"),
        "protected_model_code_sha256": _sha256(Path(__file__).resolve()),
        "protected_surface_created": False,
    }
    for key, value in expected.items():
        if identity.get(key) != value:
            raise RuntimeError(f"N9 candidate identity differs at {key}")
    checkpoints = identity.get("checkpoints") or []
    if [row.get("seed") for row in checkpoints] != list(DistillerConfig().seeds):
        raise RuntimeError("N9 checkpoint seed set is incomplete")
    for row in checkpoints:
        path = output / str(row.get("path", ""))
        if not path.is_file() or path.parent.resolve() != output.resolve():
            raise RuntimeError("N9 checkpoint is missing or redirected")
        if row.get("bytes") != path.stat().st_size or row.get("sha256") != _sha256(path):
            raise RuntimeError("N9 checkpoint digest or size mismatch")
        document = torch.load(path, map_location="cpu", weights_only=True)
        if (
            document.get("schema") != "frothseg.constraint-distill-checkpoint/v1"
            or document.get("seed") != row["seed"]
            or document.get("config") != DistillerConfig().as_dict()
            or document.get("feature_schema") != list(FEATURE_NAMES)
        ):
            raise RuntimeError("N9 checkpoint metadata differs from the frozen identity")
    return identity


def predict_members(output: Path, n8_output: Path, features: np.ndarray) -> np.ndarray:
    import torch

    identity = verify_identity(output, n8_output)
    features = np.asarray(features, np.float64)
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES) or not np.isfinite(features).all():
        raise ValueError("N9 protected inference feature matrix is invalid")
    outputs = np.empty((len(features), 3, 2), np.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for member, row in enumerate(identity["checkpoints"]):
        document = torch.load(output / row["path"], map_location="cpu", weights_only=True)
        mean = document["mean"].numpy()
        scale = document["scale"].numpy()
        model = _network(features.shape[1], DistillerConfig()).to(device)
        model.load_state_dict(document["state_dict"])
        model.eval()
        normalized = (features - mean) / scale
        with torch.inference_mode():
            raw = model(torch.as_tensor(normalized, dtype=torch.float32, device=device))
            outputs[:, member, 0] = raw[:, : len(ARM_NAMES)].argmax(1).cpu().numpy()
            outputs[:, member, 1] = raw[:, len(ARM_NAMES)].sigmoid().cpu().numpy()
    return outputs


def select_predictions(member_outputs: np.ndarray, feature_valid: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    member_outputs = np.asarray(member_outputs, np.float64)
    feature_valid = np.asarray(feature_valid, bool)
    if member_outputs.shape != (len(feature_valid), 3, 2):
        raise ValueError("N9 protected member output shape is invalid")
    selected, decisions = [], []
    for index in range(len(feature_valid)):
        arm, decision = choose_arm(member_outputs[index], feature_valid=bool(feature_valid[index]))
        selected.append(arm)
        decisions.append(decision)
    return np.asarray(selected, np.int8), decisions

