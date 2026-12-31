"""Command-line entry point for the local realism data registry."""

import argparse
import csv
import json
import sys
from pathlib import Path

from .registry import DEFAULT_REGISTRY, load_registry, register, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Verify manifest structure and trajectory checksums")
    commands.add_parser("report", help="Report archive and independent validation coverage")
    registration = commands.add_parser("register", help="Register a trajectory from a local metadata JSON file")
    registration.add_argument("metadata", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "register":
            output = register(args.registry, args.metadata)
        else:
            entries = load_registry(args.registry)
            output = report(entries) if args.command == "report" else {"registered": len(entries)}
    except (ValueError, OSError, csv.Error) as exc:
        print(f"dataset registry: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
