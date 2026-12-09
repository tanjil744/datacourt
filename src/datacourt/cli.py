"""Run the synthetic demo or a multi-seed benchmark and optionally persist evidence as JSON."""

import argparse
import json
import sys
from pathlib import Path

from datacourt.agents import MODELS
from datacourt.cases import SCENARIOS, make_case
from datacourt.workflow import investigate

EXIT_CODES = {"passed": 0, "failed": 1, "needs_review": 2}


def seed_list(text: str) -> list[int]:
    """Accept '0-9', '1,2,5' or a mix such as '0-4,10'."""
    seeds = []
    for part in text.split(","):
        start, _, end = part.strip().partition("-")
        seeds.extend(range(int(start), int(end) + 1) if end else [int(start)])
    if not seeds or len(seeds) > 1000 or any(s < 0 for s in seeds):
        raise argparse.ArgumentTypeError("Use 1-1000 non-negative seeds, such as 0-9")
    return seeds


def write(text: str, output: Path | None):
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Investigate a seeded tabular classification case")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run a synthetic case in the terminal")
    demo.add_argument("--scenario", choices=SCENARIOS, default="combined")
    demo.add_argument("--model", choices=MODELS, default="tree")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--output", type=Path)
    bench = commands.add_parser("benchmark", help="Repeat every scenario over several seeds")
    bench.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    bench.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    bench.add_argument("--seeds", type=seed_list, default=list(range(5)))
    bench.add_argument("--output", type=Path)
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
    if args.command == "benchmark":
        from datacourt.benchmark import format_table, run_benchmark
        total = len(args.scenarios) * len(args.models) * len(args.seeds)
        done = 0

        def progress(scenario, model, seed):
            nonlocal done
            done += 1
            print(f"\r{done}/{total} {scenario} {model} seed {seed}".ljust(60), end="", file=sys.stderr, flush=True)

        result = run_benchmark(args.scenarios, args.models, args.seeds, progress)
        print(file=sys.stderr)
        write(json.dumps(result, indent=2, allow_nan=False) + "\n", args.output)
        print(format_table(result))
        print(f"Clean controls with any finding: {result['clean_controls_with_any_finding']}")
        return 0
    report = investigate(make_case(args.scenario, args.seed), args.model)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    write(text, args.output)
    print(text, end="")
    return EXIT_CODES[report["verification"]["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
