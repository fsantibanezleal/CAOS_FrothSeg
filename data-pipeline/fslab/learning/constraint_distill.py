"""Production inference for the confirmed ConstraintDistill selector.

ConstraintDistill is an offline composite method.  It runs the frozen LamellaStar,
Cellpose-SAM, and AffinityGraph/MorphAffinity arms, extracts the preregistered truth-free
feature vector, and applies the three-member unanimous router.  The implementation loads only
repository release assets; research custody directories are never an inference dependency.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from skimage.transform import resize

from .multitask_models import build_model as build_multitask, probabilities_to_instances


ARM_NAMES = ("n1", "cellpose_sam", "morph_affinity")
IMAGE_FEATURE_NAMES = (
    "image_mean", "image_std", "image_q10", "image_q50", "image_q90",
    "image_dark_fraction", "image_glare_fraction", "image_gradient_mean",
    "image_gradient_std", "image_laplacian_variance", "image_entropy",
)
ARM_FEATURE_SUFFIXES = (
    "failure", "count", "foreground_fraction", "d10", "d50", "d90", "d32",
    "diameter_cv", "boundary_gradient_support",
)
PAIR_FEATURE_SUFFIXES = (
    "count_relative_difference", "d32_relative_difference", "foreground_iou", "boundary_iou",
)
PAIR_NAMES = tuple(f"{left}__{right}" for left, right in itertools.combinations(ARM_NAMES, 2))
FEATURE_NAMES = (
    *IMAGE_FEATURE_NAMES,
    *(f"{arm}_{suffix}" for arm in ARM_NAMES for suffix in ARM_FEATURE_SUFFIXES),
    *(f"{pair}_{suffix}" for pair in PAIR_NAMES for suffix in PAIR_FEATURE_SUFFIXES),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _build_affinity_graph():
    import torch
    from torch import nn

    class ResidualBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels), nn.SiLU(),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
            )
            self.activation = nn.SiLU()

        def forward(self, tensor):
            return self.activation(tensor + self.body(tensor))

    class AffinityGraphNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(5, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU()
            )
            self.enc1 = ResidualBlock(32)
            self.down1 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
            self.enc2 = ResidualBlock(64)
            self.down2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
            self.bottleneck = ResidualBlock(128)
            self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.SiLU(), ResidualBlock(64))
            self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(), ResidualBlock(32))
            self.head = nn.Conv2d(32, 3, 1)

        def forward(self, tensor):
            one = self.enc1(self.stem(tensor))
            two = self.enc2(self.down1(one))
            center = self.bottleneck(self.down2(two))
            up_two = self.up2(center)
            if up_two.shape[-2:] != two.shape[-2:]:
                up_two = torch.nn.functional.interpolate(
                    up_two, size=two.shape[-2:], mode="bilinear", align_corners=False
                )
            two_out = self.dec2(torch.cat((up_two, two), 1))
            up_one = self.up1(two_out)
            if up_one.shape[-2:] != one.shape[-2:]:
                up_one = torch.nn.functional.interpolate(
                    up_one, size=one.shape[-2:], mode="bilinear", align_corners=False
                )
            return self.head(self.dec1(torch.cat((up_one, one), 1)))

    return AffinityGraphNet()


def _decode_affinity(
    fields: np.ndarray, *, foreground_threshold: float, affinity_threshold: float,
    minimum_instance_size: int,
) -> np.ndarray:
    fields = np.asarray(fields, np.float32)
    if fields.ndim != 3 or fields.shape[0] != 3:
        raise ValueError("expected 3 x H x W affinity fields")
    foreground = fields[0] >= foreground_threshold
    result = np.zeros(foreground.shape, np.int32)
    coords = np.argwhere(foreground)
    if not len(coords):
        return result
    index = np.full(foreground.shape, -1, np.int32)
    index[foreground] = np.arange(len(coords), dtype=np.int32)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    right = foreground[:, :-1] & foreground[:, 1:] & (fields[1, :, :-1] >= affinity_threshold)
    if right.any():
        left_index, right_index = index[:, :-1][right], index[:, 1:][right]
        rows.extend((left_index, right_index))
        cols.extend((right_index, left_index))
    down = foreground[:-1] & foreground[1:] & (fields[2, :-1] >= affinity_threshold)
    if down.any():
        upper, lower = index[:-1][down], index[1:][down]
        rows.extend((upper, lower))
        cols.extend((lower, upper))
    if rows:
        row, column = np.concatenate(rows), np.concatenate(cols)
        graph = sparse.coo_matrix(
            (np.ones(len(row), np.uint8), (row, column)), shape=(len(coords), len(coords))
        ).tocsr()
    else:
        graph = sparse.csr_matrix((len(coords), len(coords)), dtype=np.uint8)
    _, components = csgraph.connected_components(graph, directed=False, return_labels=True)
    counts = np.bincount(components)
    remap = {
        component: label
        for label, component in enumerate(
            (component for component, count in enumerate(counts) if count >= minimum_instance_size), 1
        )
    }
    for (y, x), component in zip(coords, components, strict=True):
        result[y, x] = remap.get(int(component), 0)
    return result


def _associations(candidate: np.ndarray, reference: np.ndarray) -> list[tuple[int, int, float]]:
    rows = []
    for label in np.unique(candidate):
        if label == 0:
            continue
        pixels = candidate == label
        values, counts = np.unique(reference[pixels], return_counts=True)
        positive = values > 0
        if not np.any(positive):
            continue
        values, counts = values[positive], counts[positive]
        best = int(np.argmax(counts))
        rows.append((int(label), int(values[best]), float(counts[best] / np.count_nonzero(pixels))))
    return rows


def _morph_affinity(n5: np.ndarray, cellpose: np.ndarray) -> np.ndarray:
    repaired = np.asarray(n5, np.int32).copy()
    eligible = [row for row in _associations(repaired, cellpose) if row[2] >= 0.9]
    grouped: dict[int, list[int]] = {}
    for candidate_label, reference_label, _ in eligible:
        grouped.setdefault(reference_label, []).append(candidate_label)
    source = repaired.copy()
    for labels in grouped.values():
        target = min(labels)
        for label in labels:
            repaired[source == label] = target
    if not np.array_equal(repaired > 0, source > 0):
        raise RuntimeError("MorphAffinity changed AffinityGraph foreground support")
    return repaired


def _boundaries(labels: np.ndarray) -> np.ndarray:
    boundary = np.zeros(labels.shape, bool)
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[:, :-1] |= labels[:, 1:] != labels[:, :-1]
    boundary[1:] |= labels[1:] != labels[:-1]
    boundary[:-1] |= labels[1:] != labels[:-1]
    return boundary & (labels > 0)


def _diameters(labels: np.ndarray) -> np.ndarray:
    _, counts = np.unique(labels[labels > 0], return_counts=True)
    return 2.0 * np.sqrt(counts.astype(np.float64) / np.pi)


def _d32(diameters: np.ndarray) -> float:
    denominator = float(np.sum(diameters**2))
    return float(np.sum(diameters**3) / denominator) if denominator else 0.0


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    union = int(np.count_nonzero(left | right))
    return float(np.count_nonzero(left & right) / union) if union else 1.0


def _relative(left: float, right: float) -> float:
    return abs(left - right) / max(abs(left), abs(right), 1e-9)


def _features(image: np.ndarray, predictions: dict[str, np.ndarray]) -> np.ndarray:
    image = np.asarray(image, np.float64)
    lower, upper = float(image.min()), float(image.max())
    normalized = (image - lower) / (upper - lower) if upper > lower else np.zeros_like(image)
    gy, gx = np.gradient(normalized)
    gradient = np.hypot(gx, gy)
    laplacian = (-4 * normalized + np.roll(normalized, 1, 0) + np.roll(normalized, -1, 0)
                 + np.roll(normalized, 1, 1) + np.roll(normalized, -1, 1))
    q10, q50, q90 = np.quantile(normalized, (0.1, 0.5, 0.9))
    counts, _ = np.histogram(normalized, bins=32, range=(0.0, 1.0))
    probabilities = counts[counts > 0].astype(np.float64) / normalized.size
    values = [
        float(normalized.mean()), float(normalized.std()), float(q10), float(q50), float(q90),
        float(np.mean(normalized <= 0.1)), float(np.mean(normalized >= 0.95)),
        float(gradient.mean()), float(gradient.std()), float(laplacian.var()),
        float(-np.sum(probabilities * np.log2(probabilities))),
    ]
    states = {}
    for arm in ARM_NAMES:
        labels = np.asarray(predictions[arm], np.int32)
        diameters = _diameters(labels)
        foreground, boundary = labels > 0, _boundaries(labels)
        d10, d50, d90 = np.quantile(diameters, (0.1, 0.5, 0.9)) if diameters.size else (0, 0, 0)
        mean = float(diameters.mean()) if diameters.size else 0.0
        count, diameter = float(len(diameters)), _d32(diameters)
        values.extend((
            0.0, count, float(foreground.mean()), float(d10), float(d50), float(d90), diameter,
            float(diameters.std() / mean) if mean else 0.0,
            float(gradient[boundary].mean()) if boundary.any() else 0.0,
        ))
        states[arm] = foreground, boundary, count, diameter
    for left, right in itertools.combinations(ARM_NAMES, 2):
        left_fg, left_boundary, left_count, left_d32 = states[left]
        right_fg, right_boundary, right_count, right_d32 = states[right]
        values.extend((
            _relative(left_count, right_count), _relative(left_d32, right_d32),
            _iou(left_fg, right_fg), _iou(left_boundary, right_boundary),
        ))
    vector = np.asarray(values, np.float64)
    if vector.shape != (len(FEATURE_NAMES),) or not np.isfinite(vector).all():
        raise RuntimeError("ConstraintDistill feature contract produced an invalid vector")
    return vector


def _build_router(feature_count: int, width: int = 64):
    from torch import nn

    return nn.Sequential(
        nn.Linear(feature_count, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
        nn.Linear(width, len(ARM_NAMES) + 1),
    )


class ConstraintDistillPredictor:
    """Load the complete frozen dependency graph and return a mask plus decision evidence."""

    def __init__(self, model_dir: Path, *, device: str = "cuda") -> None:
        import torch
        from cellpose import models as cellpose_models

        self.model_dir = Path(model_dir)
        self.root = self.model_dir.parents[1]
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("ConstraintDistill production inference requires CUDA")
        self.manifest = json.loads((self.model_dir / "asset-manifest.json").read_text())
        if self.manifest.get("schema") != "frothseg.constraint-distill-release/v1":
            raise RuntimeError("ConstraintDistill asset manifest schema mismatch")
        for row in self.manifest["assets"]:
            path = self.model_dir / row["path"]
            if not path.is_file() or path.stat().st_size != row["bytes"] or _sha256(path) != row["sha256"]:
                raise RuntimeError(f"ConstraintDistill release asset mismatch: {row['path']}")

        n1_dir = self.root / "models/lamellastar-v1"
        n1_run = json.loads((n1_dir / "run.json").read_text())
        self.n1_calibration = n1_run["calibration"]
        self.n1_models = []
        for member in n1_run["members"]:
            path = n1_dir / member["weights"]["path"]
            if _sha256(path) != member["weights"]["sha256"]:
                raise RuntimeError("LamellaStar dependency checksum mismatch")
            model = build_multitask("lamellastar", int(member["config"]["base_channels"]))
            with np.load(path) as archive:
                model.load_state_dict({name: torch.from_numpy(archive[name]) for name in archive.files})
            self.n1_models.append(model.to(self.device).eval())

        self.affinity_models = []
        for row in self.manifest["assets"]:
            if not row["path"].startswith("affinity-graph/"):
                continue
            document = torch.load(self.model_dir / row["path"], map_location="cpu", weights_only=False)
            model = _build_affinity_graph()
            model.load_state_dict(document["model"])
            self.affinity_models.append(model.to(self.device).eval())
        self.affinity_calibration = self.manifest["affinity_graph"]["calibration"]

        self.router_members = []
        for row in self.manifest["assets"]:
            if not row["path"].startswith("router/"):
                continue
            document = torch.load(self.model_dir / row["path"], map_location="cpu", weights_only=True)
            if document["feature_schema"] != list(FEATURE_NAMES):
                raise RuntimeError("ConstraintDistill router feature schema mismatch")
            model = _build_router(len(FEATURE_NAMES))
            model.load_state_dict(document["state_dict"])
            self.router_members.append((
                model.to(self.device).eval(), document["mean"].numpy(), document["scale"].numpy()
            ))
        if len(self.n1_models) != 3 or len(self.affinity_models) != 3 or len(self.router_members) != 3:
            raise RuntimeError("ConstraintDistill dependency ensemble is incomplete")

        cellpose_run = json.loads((self.root / "models/cellpose-sam-cpsam-v2/run.json").read_text())
        checkpoint = cellpose_run["fine_tuning"]["checkpoint"]
        checkpoint_path = self.root / checkpoint["path"]
        if checkpoint_path.stat().st_size != checkpoint["bytes"] or _sha256(checkpoint_path) != checkpoint["sha256"]:
            raise RuntimeError("Cellpose-SAM dependency checksum mismatch")
        self.cellpose = cellpose_models.CellposeModel(
            gpu=True, pretrained_model=str(checkpoint_path), use_bfloat16=True
        )

    def _arms(self, image: np.ndarray) -> dict[str, np.ndarray]:
        import torch

        image = np.asarray(image, np.float32)
        if image.ndim != 2 or not np.isfinite(image).all():
            raise ValueError("ConstraintDistill expects one finite grayscale image")
        small = resize(image, (192, 192), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
        tensor = torch.from_numpy(small)[None, None].to(self.device)
        with torch.inference_mode():
            n1_logits = torch.stack([model(tensor)[0] for model in self.n1_models]).mean(0)
            n1_small = torch.sigmoid(n1_logits).cpu().numpy()
            affinity_input = torch.cat((tensor, torch.sigmoid(n1_logits)[None]), 1)
            fields = torch.stack([model(affinity_input)[0].sigmoid() for model in self.affinity_models]).mean(0)
            fields = fields.cpu().numpy()
        n1_probabilities = np.stack([
            resize(channel, image.shape, order=1, preserve_range=True) for channel in n1_small
        ])
        scale = max(image.shape) / 192
        n1 = probabilities_to_instances(
            n1_probabilities,
            foreground_threshold=self.n1_calibration["foreground_threshold"],
            boundary_threshold=self.n1_calibration["boundary_threshold"],
            marker_threshold=self.n1_calibration["marker_threshold"],
            min_distance=max(1, int(round(self.n1_calibration["min_distance"] * scale))),
            center_weight=self.n1_calibration.get("center_weight", 0.5),
        ).astype(np.int32)
        n5_small = _decode_affinity(fields, **self.affinity_calibration)
        n5 = resize(n5_small, image.shape, order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)
        masks, _, _ = self.cellpose.eval(
            [image], batch_size=1, channel_axis=None, normalize=True, diameter=None,
            flow_threshold=0.4, cellprob_threshold=0.0, min_size=5,
        )
        cellpose = np.asarray(masks[0], np.int32)
        return {"n1": n1, "cellpose_sam": cellpose, "morph_affinity": _morph_affinity(n5, cellpose)}

    def predict_with_decision(self, image: np.ndarray) -> tuple[np.ndarray, dict]:
        import torch

        arms = self._arms(image)
        features = _features(image, arms)
        outputs = []
        with torch.inference_mode():
            for model, mean, scale in self.router_members:
                normalized = (features - mean) / scale
                raw = model(torch.as_tensor(normalized, dtype=torch.float32, device=self.device)[None])[0]
                outputs.append((int(raw[:3].argmax().item()), float(raw[3].sigmoid().item())))
        outputs_array = np.asarray(outputs, np.float64)
        choices = outputs_array[:, 0].astype(np.int8)
        if np.all(outputs_array[:, 1] >= 0.5):
            selected, reason = 1, "unanimous-fine-risk-override"
        elif np.all(choices == choices[0]):
            selected, reason = int(choices[0]), "unanimous-distilled-arm"
        else:
            selected, reason = 0, "ensemble-disagreement-fallback"
        arm = ARM_NAMES[selected]
        return arms[arm], {
            "arm": arm,
            "reason": reason,
            "member_choices": [ARM_NAMES[int(value)] for value in choices],
            "fine_probabilities": outputs_array[:, 1].tolist(),
        }

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.predict_with_decision(image)[0]


def load_constraint_distill(model_dir: Path, *, device: str = "cuda") -> ConstraintDistillPredictor:
    return ConstraintDistillPredictor(model_dir, device=device)
