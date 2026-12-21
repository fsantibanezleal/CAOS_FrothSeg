"""Explicit N9 working-mechanism commands; protected execution is separate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .mechanism import authorize_protected_design, run_from_cache, verify_result


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute one N9 ConstraintDistill working stage")
    parser.add_argument("stage", choices=("mechanism", "verify", "authorize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n8-output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "mechanism":
        result = run_from_cache(args.output, args.n8_output)
    elif args.stage == "verify":
        result = verify_result(args.output, args.n8_output)
    else:
        result = authorize_protected_design(args.output, args.n8_output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

