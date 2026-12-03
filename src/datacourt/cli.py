"""Run the synthetic demo and optionally persist its evidence as JSON."""

import argparse
import json
from pathlib import Path

from datacourt.agents import MODELS
from datacourt.cases import SCENARIOS, make_case
from datacourt.workflow import investigate


def main() -> int:
    parser = argparse.ArgumentParser(description="Investigate a seeded tabular classification case")
    parser.add_argument("command", choices=["demo"])
    parser.add_argument("--scenario", choices=SCENARIOS, default="combined")
    parser.add_argument("--model", choices=MODELS, default="tree")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = investigate(make_case(args.scenario, args.seed), args.model)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["verification"]["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
