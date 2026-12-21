"""Promote the frozen ConstraintDistill dependency closure into the product repository.

The scientific runs live under ``CAOS_TRAINING_ROOT``.  Product inference must not depend on
that workstation path, so this command verifies the frozen checkpoint identities, copies only
the six required learned assets, and writes a content-addressed bundle manifest.  It is safe to
rerun: an existing byte-identical release is retained and any mismatch fails closed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "models/constraint-distill-v1"
EXPECTED = {
    "affinity-graph/seed-20261230.pt": (2865615, "214887b0d10e646093221f54669532766dc255c595a48c2fa29e8d22ecb27997"),
    "affinity-graph/seed-20261231.pt": (2865615, "4db4708a0d29ba7c5229b0c79f5590e7064e6039cc88c08b24761c9e76e5bafd"),
    "affinity-graph/seed-20261232.pt": (2865615, "c8c03ab37d15b2b403e90cc5b9c958d120f0255d7e5e0207cd0fd89716a21ef8"),
    "router/member-2027010901.pt": (37445, "67449d82055f4808640ff0a39d116dfe2b7aa193003757115333aa3605e15559"),
    "router/member-2027010902.pt": (37445, "020e7ef366a2d1df3bafbaca97ba9088815d76a5205b3bb1531bee4358b4d23d"),
    "router/member-2027010903.pt": (37445, "6ccdd5799bfc7e9e993fbae8405bfde7d54db4d7d9479cb38466c791454142f9"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, document: dict) -> None:
    data = json.dumps(document, indent=2, sort_keys=True) + "\n"
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    temporary.write_text(data, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def source_paths(training_root: Path) -> dict[str, Path]:
    n5 = training_root / "n5-affinity-graph"
    n9 = training_root / "n9-constraint-distill"
    return {
        **{
            f"affinity-graph/seed-{seed}.pt": n5 / "members" / f"seed-{seed}" / "selected.pt"
            for seed in (20261230, 20261231, 20261232)
        },
        **{
            f"router/member-{seed}.pt": n9 / f"member-{seed}.pt"
            for seed in (2027010901, 2027010902, 2027010903)
        },
    }


def main() -> int:
    training_root = Path(os.environ.get("CAOS_TRAINING_ROOT", r"E:\_Training\FrothSeg")).resolve()
    sources = source_paths(training_root)
    DESTINATION.mkdir(parents=True, exist_ok=True)
    rows = []
    for relative, source in sources.items():
        expected_bytes, expected_sha = EXPECTED[relative]
        if not source.is_file() or source.stat().st_size != expected_bytes or sha256(source) != expected_sha:
            raise RuntimeError(f"frozen source checkpoint differs: {source}")
        destination = DESTINATION / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and (
            destination.stat().st_size != expected_bytes or sha256(destination) != expected_sha
        ):
            raise RuntimeError(f"existing promoted checkpoint differs: {destination}")
        if not destination.exists():
            temporary = destination.with_suffix(f"{destination.suffix}.{os.getpid()}.tmp")
            shutil.copyfile(source, temporary)
            if temporary.stat().st_size != expected_bytes or sha256(temporary) != expected_sha:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"checkpoint copy verification failed: {relative}")
            os.replace(temporary, destination)
        rows.append({"path": relative, "bytes": expected_bytes, "sha256": expected_sha})

    n5_identity = json.loads((training_root / "n5-affinity-graph/candidate-identity.json").read_text())
    n9_identity_path = training_root / "n9-constraint-distill/candidate-identity.json"
    n9_identity = json.loads(n9_identity_path.read_text())
    if n5_identity.get("method") != "affinity_graph" or n9_identity.get("candidate") != "ConstraintDistill":
        raise RuntimeError("source candidate identity is invalid")
    if n9_identity.get("checkpoints") != [
        {"seed": seed, "path": f"member-{seed}.pt", "bytes": EXPECTED[f"router/member-{seed}.pt"][0],
         "sha256": EXPECTED[f"router/member-{seed}.pt"][1]}
        for seed in (2027010901, 2027010902, 2027010903)
    ]:
        raise RuntimeError("ConstraintDistill identity does not bind the promoted router checkpoints")

    closure = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    manifest = {
        "schema": "frothseg.constraint-distill-release/v1",
        "method_id": "N9",
        "slug": "constraint_distill",
        "state": "confirmed-controlled-synthetic",
        "assets": rows,
        "asset_count": len(rows),
        "asset_bytes": sum(row["bytes"] for row in rows),
        "asset_closure_sha256": hashlib.sha256(closure).hexdigest(),
        "affinity_graph": {
            "seeds": n5_identity["seeds"],
            "calibration": n5_identity["calibration"],
            "source_identity_sha256": hashlib.sha256(
                json.dumps(n5_identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        },
        "router": {
            "config": n9_identity["config"],
            "feature_schema": n9_identity["feature_schema"],
            "training_allocation": n9_identity["training_allocation"],
            "source_identity_file_sha256": sha256(n9_identity_path),
            "confirmed_result": "research/frontier/constraint_distill/CONFIRMATION_RESULT.json",
        },
        "transitive_dependencies": [
            "models/lamellastar-v1",
            "models/cellpose-sam-cpsam-v2",
        ],
    }
    write_json(DESTINATION / "asset-manifest.json", manifest)
    print(json.dumps({"destination": str(DESTINATION), "assets": len(rows), "bytes": manifest["asset_bytes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
