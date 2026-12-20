"""Standard-library verification for the committed still, temporal, and video showcase.

This module is intentionally dependency-free so the deployment workflow can enforce product
completeness without installing the scientific image stack or executing a pipeline stage.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from .model_registry import METHODS as REGISTERED_METHODS

CANONICAL_CASE_IDS = (
    "mono-clean",
    "poly-normal",
    "fine-froth",
    "coarse-froth",
    "glare-storm",
    "watery",
    "motion-fast",
    "defocus",
    "high-load",
    "low-light-noise",
    "edge-framing",
    "bursting",
    "empty-control",
)
PRIMARY_EXCLUDED_CASE_IDS = ("empty-control",)
TEMPORAL_CASE_IDS = (
    "poly-normal",
    "fine-froth",
    "glare-storm",
    "motion-fast",
    "bursting",
)
TEMPORAL_FRAMES = 8
FRAMEWISE_MODE = "framewise_segmentation_with_iou_identity_association"
FRAMEWISE_PROTOCOL = "independent per-frame inference, followed by greedy IoU identity association"
NATIVE_VIDEO_MODE = "native_prompted_video_propagation"
NATIVE_VIDEO_PROTOCOL = "first-frame ground-truth mask prompts; forward propagation"


def _temporal_prediction_sources() -> dict[str, dict]:
    sources: dict[str, dict] = {}
    for method in REGISTERED_METHODS:
        native = method.id == "L7"
        sources[method.id] = {
            "report_path": f"temporal/{method.slug}.json",
            "mode": NATIVE_VIDEO_MODE if native else FRAMEWISE_MODE,
            "protocol": NATIVE_VIDEO_PROTOCOL if native else FRAMEWISE_PROTOCOL,
            "required_cases": TEMPORAL_CASE_IDS,
        }
    return sources


TEMPORAL_PREDICTION_SOURCES = _temporal_prediction_sources()
TEMPORAL_METRIC_FIELDS = (
    "frames",
    "matched_gt_instances",
    "false_positive_instances",
    "false_negative_instances",
    "id_switches",
    "id_switch_rate",
    "mean_frame_coverage",
    "id_precision",
    "id_recall",
    "idf1",
    "detection_accuracy",
    "association_accuracy",
    "hota",
    "track_fragmentations",
    "event_true_positives",
    "event_false_positives",
    "event_false_negatives",
    "event_precision",
    "event_recall",
    "event_f1",
    "flow_epe_px",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _label_runs_have_foreground(payload: bytes) -> bool:
    if len(payload) < 20 or len(payload) % 4:
        return False
    magic, version, width, height, pair_count = struct.unpack_from("<5I", payload)
    if magic != 0x46534C52 or version != 1 or width == 0 or height == 0:
        return False
    if len(payload) != 20 + pair_count * 8:
        return False
    covered = 0
    foreground = False
    for offset in range(20, len(payload), 8):
        value, count = struct.unpack_from("<2I", payload, offset)
        covered += count
        foreground = foreground or (value != 0 and count != 0)
    return covered == width * height and foreground


def verify_temporal_prediction(
    prediction: dict,
    *,
    case_id: str,
    derived_root: Path,
) -> tuple[list[str], set[str]]:
    """Validate one published sequence-method row and return its owned paths."""
    method_id = prediction.get("method_id")
    label = f"{method_id}/{case_id}"
    errors: list[str] = []
    paths: set[str] = set()
    if set(TEMPORAL_METRIC_FIELDS) - set(prediction.get("metrics", {})):
        errors.append(f"incomplete temporal metrics: {label}")

    def checked(relative: object, expected_sha256: object, kind: str) -> Path | None:
        if not isinstance(relative, str):
            errors.append(f"missing temporal {kind} path: {label}")
            return None
        path = derived_root / relative
        if not path.is_file() or _sha256(path) != expected_sha256:
            errors.append(f"missing or stale temporal {kind}: {label}")
            return None
        paths.add(relative)
        return path

    events_path = checked(
        prediction.get("events_path"), prediction.get("events_sha256"), "event log"
    )
    if events_path is not None:
        events = json.loads(events_path.read_text(encoding="utf-8"))
        if (
            len(events.get("truth_events", [])) != prediction.get("truth_event_count")
            or len(events.get("predicted_events", []))
            != prediction.get("predicted_event_count")
        ):
            errors.append(f"temporal event counts disagree with the log: {label}")

    evidence_relative = prediction.get("evidence_path")
    if isinstance(evidence_relative, str):
        evidence_path = derived_root / evidence_relative
        if (
            not evidence_path.is_file()
            or _sha256(evidence_path) != prediction.get("evidence_sha256")
        ):
            errors.append(f"missing or stale temporal source evidence: {label}")
    else:
        errors.append(f"missing temporal source evidence path: {label}")

    frames = prediction.get("frames", [])
    if (
        len(frames) != TEMPORAL_FRAMES
        or {frame.get("frame_index") for frame in frames} != set(range(TEMPORAL_FRAMES))
    ):
        errors.append(f"incomplete temporal prediction frames: {label}")
    for frame in frames:
        path = checked(
            frame.get("prediction_path"), frame.get("prediction_sha256"), "prediction"
        )
        if path is not None and not _label_runs_have_foreground(path.read_bytes()):
            errors.append(f"empty temporal prediction: {label}/{frame.get('frame_index')}")
    return errors, paths


def verify_sequence_video_bundle(
    summary: dict,
    *,
    derived_root: Path,
) -> tuple[list[str], set[str]]:
    """Verify the nested delivery-video manifest and return every owned relative path."""
    errors: list[str] = []
    paths: set[str] = set()
    relative_manifest = summary.get("manifest_path")
    manifest_path = (
        derived_root / relative_manifest
        if isinstance(relative_manifest, str) and relative_manifest
        else None
    )
    if manifest_path is None or not manifest_path.is_file():
        return ["missing sequence-video manifest"], paths
    paths.add(relative_manifest)
    if _sha256(manifest_path) != summary.get("manifest_sha256"):
        return ["sequence-video manifest hash is stale"], paths
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"sequence-video manifest is unreadable: {exc}"], paths

    expected_outputs = len(TEMPORAL_CASE_IDS) * 2
    source_manifest = derived_root / "showcase/temporal/manifest.json"
    if (
        document.get("schema") != "frothseg-sequence-video-manifest/1.0"
        or document.get("source_manifest") != "showcase/temporal/manifest.json"
        or not source_manifest.is_file()
        or document.get("source_manifest_sha256") != _sha256(source_manifest)
        or document.get("sequence_count") != len(TEMPORAL_CASE_IDS)
        or document.get("frames_per_sequence") != TEMPORAL_FRAMES
        or summary.get("artifact_count") != expected_outputs
        or summary.get("hashed_file_count") != expected_outputs + 1
        or summary.get("sequence_count") != len(TEMPORAL_CASE_IDS)
        or summary.get("containers") != ["mp4", "webm"]
        or summary.get("complete") is not True
    ):
        errors.append("sequence-video summary or manifest contract is incomplete")

    sequences = document.get("sequences", [])
    if [row.get("sequence_id") for row in sequences] != list(TEMPORAL_CASE_IDS):
        errors.append("sequence-video manifest does not preserve canonical sequence order")
    output_count = 0
    for sequence in sequences:
        outputs = sequence.get("outputs", {})
        if set(outputs) != {"mp4", "webm"}:
            errors.append(
                f"sequence-video outputs are incomplete: {sequence.get('sequence_id')}"
            )
            continue
        for container, media_type in (("mp4", "video/mp4"), ("webm", "video/webm")):
            output = outputs[container]
            relative_path = output.get("path")
            path = derived_root / relative_path if isinstance(relative_path, str) else None
            if (
                path is None
                or not path.is_file()
                or output.get("media_type") != media_type
                or output.get("sha256") != _sha256(path)
                or output.get("bytes") != path.stat().st_size
            ):
                errors.append(
                    f"missing or stale sequence video: {sequence.get('sequence_id')}/{container}"
                )
            if isinstance(relative_path, str):
                if relative_path in paths:
                    errors.append(f"duplicate sequence-video path: {relative_path}")
                paths.add(relative_path)
            output_count += 1
    if output_count != expected_outputs or len(paths) != expected_outputs + 1:
        errors.append("sequence-video file inventory is incomplete")
    return errors, paths
