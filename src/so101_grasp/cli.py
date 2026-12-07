"""Command line entry points for read-only replay."""

import argparse
import json
import sys
from pathlib import Path

from .reaching import plan_approach
from .verification import review_trial


def main(argv=None):
    parser = argparse.ArgumentParser(prog="so101-grasp", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "verify", help="Recompute hold, placement, home and torque-off checks."
    ).add_argument("file", type=Path)
    commands.add_parser(
        "approach", help="Replay the reviewed SmolVLA pitch proposal."
    ).add_argument("file", type=Path)
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.file.read_text(encoding="utf-8"))
        if args.command == "verify":
            report = review_trial(data)
            passed = report["checks_passed"]
        else:
            report = plan_approach(data)
            passed = report["pitch_waypoints"] == data["recorded_pitch_waypoints"]
            report["matches_recorded_plan"] = passed
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Invalid input: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if passed else 1
