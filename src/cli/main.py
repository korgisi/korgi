"""`korgi` CLI entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence

from src.cli.doctor import DEFAULT_RECENT_LOG_LINES, run_doctor
from src.core.version import server_version


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="korgi",
        description="Korgi self-hosted agent server CLI",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"korgi {server_version()}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Show version, redacted configuration, health checks, and recent logs",
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the report as JSON",
    )
    doctor_parser.add_argument(
        "--logs",
        type=int,
        default=DEFAULT_RECENT_LOG_LINES,
        metavar="N",
        help=f"Number of recent log lines to include (default: {DEFAULT_RECENT_LOG_LINES}, 0 to omit)",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "doctor":
        if args.logs < 0:
            parser.error("--logs must be 0 or greater")
        report = asyncio.run(run_doctor(log_lines=args.logs))
        if args.as_json:
            print(json.dumps(report.to_dict(), indent=2, default=str))
        else:
            print(report.to_text())
        return 0 if report.ok else 1

    parser.print_help()
    return 2


def entrypoint() -> None:
    sys.exit(main())
