from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data/derived"
MANIFEST = DERIVED / "showcase/temporal/videos/manifest.json"
SOURCE_MANIFEST = DERIVED / "showcase/temporal/manifest.json"
SHOWCASE_MANIFEST = DERIVED / "showcase/manifest.json"
SEQUENCE_IDS = ["poly-normal", "fine-froth", "glare-storm", "motion-fast", "bursting"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_encoded_sequence_manifest_covers_every_canonical_frame_and_container() -> None:
    document = json.loads(MANIFEST.read_text(encoding="utf-8"))
    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))

    assert document["schema"] == "frothseg-sequence-video-manifest/1.0"
    assert document["source_manifest"] == "showcase/temporal/manifest.json"
    assert document["source_manifest_sha256"] == digest(SOURCE_MANIFEST)
    assert document["sequence_count"] == source["sequence_count"] == 5
    assert document["frames_per_sequence"] == source["frames_per_sequence"] == 8
    assert [row["sequence_id"] for row in document["sequences"]] == SEQUENCE_IDS

    total_bytes = 0
    for record in document["sequences"]:
        assert record["frame_count"] == 8
        assert record["fps"] == 4
        assert record["duration_seconds"] == 2.0
        assert [row["frame_index"] for row in record["source_frames"]] == list(range(8))
        for frame in record["source_frames"]:
            path = DERIVED / frame["path"]
            assert path.is_file()
            assert frame["sha256"] == digest(path)

        for container, media_type in (("webm", "video/webm"), ("mp4", "video/mp4")):
            output = record["outputs"][container]
            path = DERIVED / output["path"]
            assert path.is_file()
            assert output["media_type"] == media_type
            assert output["sha256"] == digest(path)
            assert output["bytes"] == path.stat().st_size
            assert output["bytes"] < 512 * 1024
            total_bytes += output["bytes"]
            header = path.read_bytes()[:12]
            if container == "webm":
                assert header.startswith(bytes.fromhex("1a45dfa3"))
            else:
                assert b"ftyp" in header

    assert total_bytes < 2 * 1024 * 1024


def test_video_manifest_contains_only_portable_relative_paths() -> None:
    document = json.loads(MANIFEST.read_text(encoding="utf-8"))
    paths = [document["source_manifest"]]
    for record in document["sequences"]:
        paths.extend(frame["path"] for frame in record["source_frames"])
        paths.extend(output["path"] for output in record["outputs"].values())
    assert all(not Path(path).is_absolute() and "\\" not in path and ".." not in path for path in paths)


def test_video_bundle_is_registered_in_the_canonical_showcase_identity() -> None:
    showcase = json.loads(SHOWCASE_MANIFEST.read_text(encoding="utf-8"))
    summary = showcase["temporal"]["videos"]
    assert summary == {
        "artifact_count": 10,
        "complete": True,
        "containers": ["mp4", "webm"],
        "hashed_file_count": 11,
        "manifest_path": "showcase/temporal/videos/manifest.json",
        "manifest_sha256": digest(MANIFEST),
        "sequence_count": 5,
    }
    assert showcase["hashed_file_count"] == 1251
    assert showcase["file_count"] == 1252
