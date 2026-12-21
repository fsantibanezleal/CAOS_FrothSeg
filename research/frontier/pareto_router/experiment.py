"""Explicit N8 working-data commands; protected surfaces are intentionally absent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .mechanism import authorize_protected_evaluation, run_from_cache
from .working import build_working_arms, verify_working_arms


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute one N8 ParetoRouter working-data stage")
    parser.add_argument("stage", choices=("materialize", "verify", "mechanism", "authorize"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "materialize":
        result = build_working_arms(args.output)
    elif args.stage == "verify":
        result = verify_working_arms(args.output)[0]
    elif args.stage == "mechanism":
        result = run_from_cache(args.output)
    else:
        result = authorize_protected_evaluation(args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
