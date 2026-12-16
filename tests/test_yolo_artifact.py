import hashlib
import json
import lzma
from pathlib import Path

from fslab.model_artifacts import resolve_inference_weights


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "yolo-froth-seg-v1"


def test_yolo_archive_matches_the_release_contract_and_decodes_exactly(tmp_path: Path):
    manifest = json.loads((MODEL_DIR / "run.json").read_text(encoding="utf-8"))
    spec = manifest["inference_weights"]
    archive = MODEL_DIR / spec["path"]
    assert archive.stat().st_size == spec["bytes"] <= 5 * 1024 * 1024
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == spec["sha256"]

    checkpoint, digest = resolve_inference_weights(MODEL_DIR, manifest, cache_root=tmp_path)
    assert checkpoint.is_relative_to(tmp_path)
    assert checkpoint.stat().st_size == spec["decoded"]["bytes"]
    assert digest == spec["decoded"]["sha256"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    with lzma.open(archive, "rb") as stream:
        assert hashlib.sha256(stream.read()).hexdigest() == digest


def test_yolo_resolver_rejects_a_corrupt_archive(tmp_path: Path):
    manifest = json.loads((MODEL_DIR / "run.json").read_text(encoding="utf-8"))
    archive = MODEL_DIR / manifest["inference_weights"]["path"]
    planted = tmp_path / "model"
    planted.mkdir()
    bad = planted / archive.name
    bad.write_bytes(archive.read_bytes()[:-1] + b"x")
    changed = json.loads(json.dumps(manifest))
    changed["inference_weights"]["path"] = bad.name
    try:
        resolve_inference_weights(planted, changed, cache_root=tmp_path / "cache")
    except ValueError as error:
        assert "artifact checksum mismatch" in str(error)
    else:
        raise AssertionError("corrupt archive was accepted")


def test_yolo_resolver_refuses_to_expand_inside_the_model_directory():
    manifest = json.loads((MODEL_DIR / "run.json").read_text(encoding="utf-8"))
    try:
        resolve_inference_weights(MODEL_DIR, manifest, cache_root=MODEL_DIR)
    except ValueError as error:
        assert "outside the model directory" in str(error)
    else:
        raise AssertionError("resolver expanded the checkpoint inside the repository")
