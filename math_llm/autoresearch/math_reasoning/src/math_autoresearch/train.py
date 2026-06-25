"""Planning and executable scaffold entrypoint for experiment phases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_experiment
from .planner import build_plan
from .runtime import execute_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan or execute a math autoresearch training phase")
    parser.add_argument("--config", required=True, help="Path to experiment.json")
    parser.add_argument("--phase", help="Optional phase name filter")
    parser.add_argument("--dry-run", action="store_true", help="Print the generated plan and exit")
    parser.add_argument("--write-plan", help="Optional output path for the plan JSON")
    parser.add_argument("--output-root", help="Optional directory for execution artifacts")
    args = parser.parse_args(argv)

    experiment = load_experiment(args.config)
    plan = build_plan(experiment).to_dict()

    if args.phase:
        phases = [phase for phase in plan["phase_plans"] if phase["name"] == args.phase]
        if not phases:
            raise SystemExit(f"Unknown phase {args.phase!r} for variation {experiment.name}")
        plan["phase_plans"] = phases

    if args.write_plan:
        output_path = Path(args.write_plan)
        output_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    result = execute_experiment(experiment, output_root=args.output_root, phase_name=args.phase)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())