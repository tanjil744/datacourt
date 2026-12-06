"""Repeat the investigation over seeds and summarize with uncertainty."""

from collections import Counter

import numpy as np
from scipy import stats

from datacourt.cases import CLEAN_SCENARIOS, make_case
from datacourt.workflow import investigate, versions


def mean_interval(values: list[float]) -> dict:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return {"mean": mean, "ci95": [mean, mean], "n": len(values)}
    half = float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": round(mean, 6), "ci95": [round(mean - half, 6), round(mean + half, 6)],
            "n": len(values)}


def run_benchmark(scenarios, models, seeds, progress=None) -> dict:
    rows = []
    for scenario in scenarios:
        for model in models:
            baseline, repaired, statuses, codes = [], [], Counter(), Counter()
            for seed in seeds:
                report = investigate(make_case(scenario, seed), model)
                scores = {e["name"]: e["metrics"]["balanced_accuracy"] for e in report["experiments"]}
                baseline.append(scores["baseline"])
                repaired.append(scores["repaired"])
                statuses[report["verification"]["status"]] += 1
                codes.update({finding["code"] for finding in report["findings"]})
                if progress:
                    progress(scenario, model, seed)
            rows.append({
                "scenario": scenario, "model": model, "seeds": list(seeds),
                "clean_control": scenario in CLEAN_SCENARIOS,
                "baseline_balanced_accuracy": mean_interval(baseline),
                "repaired_balanced_accuracy": mean_interval(repaired),
                "change": mean_interval(np.subtract(repaired, baseline).tolist()),
                "finding_rate": {code: count / len(seeds) for code, count in sorted(codes.items())},
                "verification": dict(statuses),
            })
    clean = [row for row in rows if row["clean_control"]]
    false_alarms = sum(sum(row["finding_rate"].values()) > 0 for row in clean)
    return {"schema_version": 1, "kind": "benchmark",
            "environment": versions("numpy", "scikit-learn", "datacourt"),
            "results": rows,
            "clean_controls_with_any_finding": f"{false_alarms} of {len(clean)}",
            "note": "Intervals are 95% t-intervals over seeds. Each seed changes both the data "
                    "and the model seed. Synthetic scenarios only."}


def format_table(result: dict) -> str:
    lines = [f"{'scenario':<17}{'model':<10}{'baseline':>10}{'repaired':>10}{'change [95% CI]':>26}  findings / verification"]
    for row in result["results"]:
        change = row["change"]
        findings = ", ".join(f"{code} {rate:.0%}" for code, rate in row["finding_rate"].items()) or "none"
        status = ", ".join(f"{name} {count}" for name, count in row["verification"].items())
        lines.append(
            f"{row['scenario']:<17}{row['model']:<10}"
            f"{row['baseline_balanced_accuracy']['mean']:>10.3f}{row['repaired_balanced_accuracy']['mean']:>10.3f}"
            f"{change['mean']:>+9.3f} [{change['ci95'][0]:+.3f}, {change['ci95'][1]:+.3f}]  {findings} / {status}")
    return "\n".join(lines)
