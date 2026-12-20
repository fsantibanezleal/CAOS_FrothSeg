"""Encode the five canonical temporal showcases as deterministic browser previews.

The PNG stacks remain the scientific inputs used by the workbench.  These compact MP4/WebM
files are delivery artifacts only: they make the temporal behavior immediately visible while
the frame-level masks, metrics, events, and provenance stay available beside them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "data/derived/showcase/temporal/manifest.json"
OUTPUT_ROOT = ROOT / "data/derived/showcase/temporal/videos"
SHOWCASE_MANIFEST = ROOT / "data/derived/showcase/manifest.json"
SEQUENCE_IDS = ("poly-normal", "fine-froth", "glare-storm", "motion-fast", "bursting")
FRAME_COUNT = 8
FPS = 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ffmpeg_path(explicit: str | None) -> str:
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_file():
            raise FileNotFoundError(f"ffmpeg not found: {candidate}")
        return str(candidate)
    resolved = shutil.which("ffmpeg")
    if resolved:
        return resolved
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("ffmpeg is required; pass --ffmpeg or install imageio-ffmpeg") from exc


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _write_json_atomic(path: Path, document: dict[str, object]) -> None:
    """Replace one JSON document without exposing a partially written release manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(document, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary_path = Path(temporary)
        if temporary_path.exists():
            temporary_path.unlink()


def register_video_bundle(
    document: dict[str, object],
    *,
    manifest_path: Path,
    output_root: Path,
    showcase_manifest: Path = SHOWCASE_MANIFEST,
) -> None:
    """Attach the independently encoded delivery bundle to the canonical showcase identity."""
    if manifest_path.parent.resolve() != output_root.resolve():
        raise ValueError("video manifest must be written inside the declared output root")
    if not showcase_manifest.is_file():
        raise FileNotFoundError(f"showcase manifest is missing: {showcase_manifest}")
    showcase = json.loads(showcase_manifest.read_text(encoding="utf-8"))
    temporal = showcase.get("temporal")
    if not isinstance(temporal, dict):
        raise ValueError("showcase manifest has no temporal contract")
    if temporal.get("manifest_path") != document.get("source_manifest"):
        raise ValueError("video bundle is not derived from the showcase temporal manifest")
    if temporal.get("manifest_sha256") != document.get("source_manifest_sha256"):
        raise ValueError("video bundle source manifest hash is stale")

    output_paths = {
        str(output["path"])
        for sequence in document.get("sequences", [])
        for output in sequence.get("outputs", {}).values()
    }
    expected_artifact_count = len(SEQUENCE_IDS) * 2
    if len(output_paths) != expected_artifact_count:
        raise ValueError("video bundle must contain one MP4 and one WebM per sequence")
    for relative_path in output_paths:
        path = ROOT / "data/derived" / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"video bundle output is missing: {relative_path}")

    relative_manifest = manifest_path.relative_to(ROOT / "data/derived").as_posix()
    temporal["videos"] = {
        "manifest_path": relative_manifest,
        "manifest_sha256": sha256(manifest_path),
        "artifact_count": expected_artifact_count,
        "hashed_file_count": expected_artifact_count + 1,
        "sequence_count": len(SEQUENCE_IDS),
        "containers": ["mp4", "webm"],
        "complete": True,
    }
    actual_files = {
        path.relative_to(showcase_manifest.parent.parent).as_posix()
        for path in showcase_manifest.parent.rglob("*")
        if path.is_file() and path != showcase_manifest
    }
    declared_video_paths = output_paths | {relative_manifest}
    if not declared_video_paths <= actual_files:
        raise ValueError("video bundle registration does not cover its generated files")
    showcase["hashed_file_count"] = len(actual_files)
    showcase["file_count"] = len(actual_files) + 1
    showcase["complete"] = bool(showcase.get("complete")) and temporal["videos"]["complete"]
    showcase["delivery_finalized_by"] = "scripts/build_sequence_videos.py"
    _write_json_atomic(showcase_manifest, showcase)


def encode(ffmpeg: str, source_pattern: Path, destination: Path, container: str) -> None:
    common = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(FPS),
        "-start_number",
        "0",
        "-i",
        str(source_pattern),
        "-frames:v",
        str(FRAME_COUNT),
        "-an",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-threads",
        "1",
    ]
    if container == "mp4":
        codec = [
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
    elif container == "webm":
        codec = [
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "31",
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-row-mt",
            "0",
            "-deadline",
            "good",
            "-cpu-used",
            "1",
        ]
    else:  # pragma: no cover - caller is a fixed two-container loop
        raise ValueError(f"unsupported container: {container}")
    _run([*common, *codec, str(destination)])


def build(*, ffmpeg: str, temp_root: Path, output_root: Path = OUTPUT_ROOT) -> dict[str, object]:
    source_document = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    sequences = {item["case_id"]: item for item in source_document["sequences"]}
    if tuple(item["case_id"] for item in source_document["sequences"]) != SEQUENCE_IDS:
        raise ValueError("temporal manifest does not match the canonical sequence order")
    if source_document["frames_per_sequence"] != FRAME_COUNT:
        raise ValueError("temporal manifest does not contain eight frames per sequence")

    temp_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.run(
        [ffmpeg, "-version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    records: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="sequence-videos-", dir=temp_root) as folder:
        stage = Path(folder)
        for sequence_id in SEQUENCE_IDS:
            sequence = sequences[sequence_id]
            frames = sequence["frames"]
            if len(frames) != FRAME_COUNT or [row["frame_index"] for row in frames] != list(
                range(FRAME_COUNT)
            ):
                raise ValueError(f"{sequence_id}: expected ordered frame indexes 0..7")
            source_paths = [ROOT / "data/derived" / row["source_path"] for row in frames]
            if any(not path.is_file() for path in source_paths):
                raise FileNotFoundError(f"{sequence_id}: canonical source frame is missing")

            outputs: dict[str, dict[str, object]] = {}
            for container, media_type in (("webm", "video/webm"), ("mp4", "video/mp4")):
                staged = stage / f"{sequence_id}.{container}"
                encode(
                    ffmpeg,
                    ROOT / "data/derived/showcase/temporal" / sequence_id / "%03d/source.png",
                    staged,
                    container,
                )
                target = output_root / staged.name
                shutil.copyfile(staged, target)
                outputs[container] = {
                    "path": target.relative_to(ROOT / "data/derived").as_posix(),
                    "media_type": media_type,
                    "sha256": sha256(target),
                    "bytes": target.stat().st_size,
                }

            records.append(
                {
                    "sequence_id": sequence_id,
                    "label": sequence["label"],
                    "frame_count": FRAME_COUNT,
                    "fps": FPS,
                    "duration_seconds": FRAME_COUNT / FPS,
                    "source_frames": [
                        {
                            "frame_index": row["frame_index"],
                            "path": row["source_path"],
                            "sha256": sha256(path),
                        }
                        for row, path in zip(frames, source_paths, strict=True)
                    ],
                    "outputs": outputs,
                }
            )

    document: dict[str, object] = {
        "schema": "frothseg-sequence-video-manifest/1.0",
        "generated_by": "scripts/build_sequence_videos.py",
        "source_manifest": SOURCE_MANIFEST.relative_to(ROOT / "data/derived").as_posix(),
        "source_manifest_sha256": sha256(SOURCE_MANIFEST),
        "encoder": encoder,
        "sequence_count": len(records),
        "frames_per_sequence": FRAME_COUNT,
        "fps": FPS,
        "sequences": records,
    }
    manifest_path = output_root / "manifest.json"
    _write_json_atomic(manifest_path, document)
    register_video_bundle(
        document,
        manifest_path=manifest_path,
        output_root=output_root,
    )
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", help="path to the ffmpeg executable")
    parser.add_argument(
        "--temp-root",
        type=Path,
        default=Path(os.environ["CAOS_TEMP_ROOT"]) if os.environ.get("CAOS_TEMP_ROOT") else None,
        help="temporary staging root (or set CAOS_TEMP_ROOT)",
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    if args.temp_root is None:
        parser.error("--temp-root or CAOS_TEMP_ROOT is required")
    build(ffmpeg=ffmpeg_path(args.ffmpeg), temp_root=args.temp_root, output_root=args.output_root)


if __name__ == "__main__":
    main()
