"""Ordered MorphAffinity protocol commands; CI never executes scientific stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluator import run_calibration, run_confirmation, run_development
from .protocol import create_and_seal_surfaces, verify_all_surfaces


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute one explicit MorphAffinity protocol stage")
    parser.add_argument(
        "stage", choices=("seal", "verify", "calibrate", "development", "confirmation")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity", type=Path)
    args = parser.parse_args()
    if args.stage == "seal":
        result = create_and_seal_surfaces(args.output)
    elif args.stage == "verify":
        result = verify_all_surfaces(args.output)
    elif args.stage == "calibrate":
        result = run_calibration(args.output)
    elif args.stage == "development":
        if args.identity is None:
            parser.error("--identity is required for fresh development")
        result = run_development(args.output, identity=args.identity)
    else:
        if args.identity is None:
            parser.error("--identity is required for confirmation")
        result = run_confirmation(args.output, identity=args.identity)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
