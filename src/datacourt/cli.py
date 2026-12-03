"""Run the synthetic demo and optionally persist its evidence as JSON."""

import argparse
import json
from pathlib import Path

from datacourt.agents import MODELS
from datacourt.cases import SCENARIOS, make_case
from datacourt.workflow import investigate


def main() -> int:
    parser = argparse.ArgumentParser(description="Investigate a seeded tabular classification case")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run a synthetic case in the terminal")
    demo.add_argument("--scenario", choices=SCENARIOS, default="combined")
    demo.add_argument("--model", choices=MODELS, default="tree")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--output", type=Path)
    gui = commands.add_parser("gui", help="Open the animated agent office")
    gui.add_argument("--port", type=int, default=8765)
    gui.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.command == "gui":
        from datacourt.gui import serve
        try:
            serve(args.port, open_browser=not args.no_browser)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Could not open DataCourt: {error}\nTry a different --port.\n")
        return 0
    report = investigate(make_case(args.scenario, args.seed), args.model)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["verification"]["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
