"""Command-line entrypoints; Codex routes requests between the two Astra roles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight", help="Read setup/state/images without commanding movement")
    preflight.add_argument("--spec", required=True)
    preflight.add_argument("--output", required=True)
    create = commands.add_parser("create", help="Freeze an instructor request and checked setup")
    create.add_argument("--request", required=True)
    create.add_argument("--root", required=True)
    create.add_argument("--spec", required=True)
    create.add_argument("--evidence", required=True, help="Successful preflight report.json")
    start = commands.add_parser("start-attempt", help="Obtain ownership and save actual starting images/state")
    start.add_argument("--example", required=True)
    start.add_argument("--attempt-id")
    call = commands.add_parser("call", help="Call one named standard motor/control function")
    call.add_argument("--attempt", required=True)
    call.add_argument("--tool", required=True)
    call.add_argument("--delta", type=float)
    call.add_argument("--duration", type=float)
    explain = commands.add_parser("explain", help="Save an explicit teacher explanation at the current point")
    explain.add_argument("--attempt", required=True)
    explain.add_argument("--text", required=True)
    judge = commands.add_parser("judge", help="Record one routed instructor judgment, at most three per example")
    judge.add_argument("--example", required=True)
    judge.add_argument("--judgment", required=True)
    final = commands.add_parser("finalize", help="Select an ended attempt and deterministically parse its exact calls")
    final.add_argument("--example", required=True)
    final.add_argument("--selected-attempt", required=True)
    check = commands.add_parser("check", help="Check saved sources, calls, selected input and labels")
    check.add_argument("--example", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            from tools import CurlTransport, run_preflight
            spec = records.read_json(args.spec)
            result = run_preflight(CurlTransport(spec["base_url"]), spec, Path(args.output))
        elif args.command == "create":
            result = records.create_example(args.request, args.root, args.spec, args.evidence)
        elif args.command == "start-attempt":
            result = records.start_attempt(args.example, args.attempt_id)
        elif args.command == "call":
            result = records.call_tool(args.attempt, args.tool, args.delta, args.duration)
        elif args.command == "explain":
            result = records.explain(args.attempt, args.text)
        elif args.command == "judge":
            result = records.judge(args.example, args.judgment)
        elif args.command == "finalize":
            result = records.finalize(args.example, args.selected_attempt)
        else:
            result = records.check_example(args.example)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 1 if args.command == "preflight" and not result.get("ready") else 0
    except (ValueError, OSError, KeyError) as error:
        print(json.dumps({"error": str(error)}, allow_nan=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
