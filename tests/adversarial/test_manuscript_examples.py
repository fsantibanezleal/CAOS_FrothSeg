"""Immutable controls for FrothSeg's native manuscript sources."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "tests/fixtures/manuscript-depth/source.json"


def test_real_published_native_examples_are_complete_and_exact():
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    files = manifest["files"]
    manuscripts = ROOT / "manuscripts"
    found = {path.relative_to(ROOT).as_posix() for path in manuscripts.rglob("*") if path.is_file()}
    assert found == set(files)
    assert manifest["technical_report"] == "manuscripts/frothseg-technical-report"
    assert manifest["method_paper"] == "manuscripts/lamellastar-evidence"
    assert not any(name.endswith(".pdf") for name in files), "source fixtures exclude compiled manuscripts"
    for name in files:
        path = ROOT / name
        raw = path.read_bytes()
        assert raw, name
        if name.endswith("coverage.json"):
            coverage = json.loads(raw)
            assert coverage["kind"] in {"technical-report", "manuscript"}
            assert isinstance(coverage["title_support"], list) and coverage["title_support"]
