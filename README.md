# DataCourt

**Investigate suspicious machine-learning results through evidence and controlled experiments.**

DataCourt is a course research project: a team of agents identifies possible flaws in a
tabular classification experiment, tests interventions, applies a repair, and reruns checks.
The research question is whether selecting experiments that distinguish competing
explanations can improve diagnosis and repair under a compute budget.

## Current milestone: reproducible baseline

This initial implementation uses **deterministic agent roles and a fixed checklist**.
It does not yet use LLMs, agent debate, information gain, or adaptive experiment selection.
Those are planned research components, and no superiority claim is made.

- Four synthetic scenarios: clean control, exact split overlap, a post-outcome input, and both flaws.
- Five roles: data detective, method auditor, experiment agent, repair agent, verification agent.
- Three classifiers: logistic regression, decision tree, and random forest.
- Independent interventions and a combined repair, evaluated on the same test population.
- Accuracy, balanced accuracy, F1, evidence, seed, and dependency versions in JSON reports.
- Tests and GitHub Actions on Python 3.11–3.14.

## Run locally

```bash
git clone https://github.com/tanjil744/datacourt.git
cd datacourt
python -m venv .venv
```

Activate the environment on Windows PowerShell with `.venv\Scripts\Activate.ps1`,
or on macOS/Linux with `source .venv/bin/activate`, then run:

```bash
python -m pip install -e ".[dev]"
python -m datacourt demo --scenario combined --model tree --seed 42 --output reports/demo.json
python -m pytest -q
```

If PowerShell blocks activation, use `.venv\Scripts\python.exe` in place of `python`.
The demo uses generated data and requires no API key, dataset download, or paid service.
The package is local project code; it is not published to PyPI.

## Open the animated GUI

After installing, run:

```bash
python -m datacourt gui
```

Your browser opens **http://127.0.0.1:8765**. Keep the terminal open while using the app.
On this workspace's Windows setup, you can also double-click **Start DataCourt.cmd**.
The launcher finds either a `.venv` inside the repository or this workspace's existing environment.

Choose a scenario, classifier, and seed, then click **Run investigation**. Five cute
characters work at desks in the Agent Office, showing actual execution events and
evidence from the Python workflow. Click a character to inspect its notebook.
After the run, use **Replay walkthrough**, **Pause replay**, and **Next step** for a
faculty demonstration. Replay uses recorded evidence and does not retrain models.
Compare the four experiment cards and download the complete JSON report.

The app runs locally with the Python standard library; no additional GUI dependency,
API key, external image service, or internet connection is required after installation.
Use `python -m datacourt gui --port 8766` if the default port is occupied, or
`--no-browser` to start without opening a tab. Press Ctrl+C in the terminal to stop.
The server binds only to loopback; this is a local demonstration app, not public hosting.

## What happens in the demo

The generator creates 1,000 binary classification records and holds out 300 for evaluation.
In the combined case, 120 test records are copied into training, and an extra feature
copies the label as an intentionally invalid post-outcome input. The agents receive
the arrays and availability metadata, without fault labels used to select repairs.

The detective finds exact feature-row overlap. The auditor checks supplied feature
availability metadata. The experiment agent retrains from scratch after each individual
intervention. The repair agent drops unavailable columns and removes overlapping
training rows. The verifier checks the resulting split and schema, preserves the test
population, and reproduces the repaired metrics.

A lower final score can be a more honest estimate. With two simultaneous flaws, removing
one may leave the score unchanged because the other still reveals the answer.
Do not interpret every score decrease as proof of a cause.

## Repository map

```text
src/datacourt/cases.py       Synthetic cases and validated case schema
src/datacourt/agents.py      Inspection, intervention, training, verification
src/datacourt/workflow.py    Fixed-checklist orchestration and evidence report
src/datacourt/cli.py         Command-line demo
src/datacourt/gui.py         Local server with actual workflow event streaming
src/datacourt/web/           Animated office, evidence notebooks, replay, result cards
tests/                      Clean controls, faults, repairs, reproducibility, CLI
docs/                       Architecture, evaluation plan, six-week roadmap
.github/workflows/tests.yml GitHub CI
```

## Limits

The demo supports finite numeric features and binary labels only. Exact-row overlap
does not cover near duplicates, entities, temporal leakage, or all data leakage.
The auditor relies on trustworthy metadata; it does not discover arbitrary proxies.
Verification means the implemented checks passed, not that a model is universally valid.
Removing contaminated training rows is a benchmark intervention, not an unbiased
procedure for redesigning a real evaluation after viewing its holdout data.
Real-data adapters, additional fault types, LLM agents, and research comparisons remain planned.

See [architecture](docs/architecture.md), [evaluation](docs/evaluation.md), and
[roadmap](docs/roadmap.md). Generated reports and local data are ignored by Git.
