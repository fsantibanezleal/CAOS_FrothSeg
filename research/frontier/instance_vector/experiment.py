"""Ordered N4 execution commands; CI never calls this module."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluator import run_confirmation, run_development
from .oracle import run as run_oracle
from .protocol import create_and_seal_confirmation
from .training import run_training


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute one explicit InstanceVector protocol stage")
    parser.add_argument("stage", choices=("seal", "oracle", "train", "development", "confirmation"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity", type=Path)
    args = parser.parse_args()
    if args.stage == "seal":
        result = create_and_seal_confirmation(args.output)
    elif args.stage == "oracle":
        result = run_oracle(output=args.output)
    elif args.stage == "train":
        result = run_training(args.output)
    elif args.stage == "development":
        result = run_development(args.output)
    else:
        if args.identity is None:
            parser.error("--identity is required for confirmation")
        result = run_confirmation(args.output, identity=args.identity)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
