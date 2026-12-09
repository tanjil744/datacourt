# DataCourt

**A research project by Md Tanjil Rahman.**

**Investigate suspicious machine-learning results through evidence and controlled experiments.**

DataCourt is a course research project: a team of agents identifies possible flaws in a
tabular classification experiment, tests interventions, applies a repair, and reruns checks.
The research question is whether selecting experiments that distinguish competing
explanations can improve diagnosis and repair under a compute budget.

## Project credit

**Project owner: Md Tanjil Rahman** ([tanjil744](https://github.com/tanjil744)).

## Current milestone: reproducible baseline

This initial implementation uses **deterministic agent roles and a fixed checklist**.
It does not yet use LLMs, agent debate, information gain, or adaptive experiment selection.
Those are planned research components, and no superiority claim is made.

- Seven synthetic scenarios: two clean controls (continuous and discrete features), copied
  test records, near-copies, a declared post-outcome input, an undeclared label proxy, and a
  combined case.
- Five roles: data detective, method auditor, experiment agent, repair agent, verification agent.
- Three classifiers: logistic regression, decision tree, and random forest.
- Independent interventions and a combined repair, evaluated on the same test population.
- Accuracy, balanced accuracy, F1 and bootstrap 95% intervals, evidence, seed, and
  dependency versions in JSON reports.
- A multi-seed benchmark command with t-intervals and a clean-control false-alarm count.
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
python -m datacourt benchmark --seeds 0-9 --output reports/benchmark.json
python -m pytest -q
```

`demo` exits with 0 when verification passes, 2 when it needs human review, and 1 when
it fails. `benchmark` runs every scenario and model over the given seeds (default `0-4`)
and takes several minutes; narrow it with `--scenarios` and `--models`.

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
The launcher uses the `.venv` inside the repository.

Choose a scenario, classifier, and seed, then click **Run investigation**. Five cute
characters work at desks in the Agent Office, showing actual execution events and
evidence from the Python workflow. Click a character to inspect its notebook.
After the run, use **Replay walkthrough**, **Pause replay**, and **Next step** for a
faculty demonstration. Replay uses recorded evidence and does not retrain models.
Compare the experiment cards and download the complete JSON report.

The office now includes typing hands, head movements, blinking, moving tools, and
walking evidence handoffs. **Animate a recorded walkthrough after each run** is on
by default so fast operations remain visible. Recorded playback is labeled; it does
not slow or fabricate the computation. Turn off **Character movement** for a still
view. Your operating system's reduced-motion preference is also respected.

## Test your own model

Click **Upload my ML model** at the top of the GUI, or open
**http://127.0.0.1:8765/#upload** directly. You can also select
**Case source → Your model and CSVs**. Select a fitted `.skops`
model, a training CSV, and a test CSV. Enter the exact target-column name and,
optionally, list feature names unavailable at prediction time (one per line).
Then click **Run investigation**.

Supported models are fitted scikit-learn `LogisticRegression`,
`DecisionTreeClassifier`, or `RandomForestClassifier`, either directly or in a
two-step `StandardScaler` pipeline. Features must be finite numeric values, with
the same names and order in both splits; the model must expect those features.
The target labels must be 0 and 1. Limits are 10 MB for the model, 2 MB / 10,000 rows
per CSV, 100 features, 1,000 trees, and 10,000 training iterations.

Export from the environment where you trained the model:

```python
import skops.io as sio
sio.dump(my_trained_model, "my_model.skops")
# If using pandas, include the target in each split and omit the index:
# train_data.to_csv("train.csv", index=False)
# test_data.to_csv("test.csv", index=False)
```

Use the same scikit-learn version as DataCourt (shown in the upload form). Pickle,
joblib, uploaded Python code, custom estimators, neural/image/language models, and
arbitrary preprocessing pipelines are not accepted. The loader inspects skops types;
only its defaults and the specifically reviewed sklearn internal `Tree` type are trusted.
See [sklearn persistence](https://scikit-learn.org/stable/model_persistence.html)
and [skops persistence](https://skops.readthedocs.io/en/stable/persistence.html).

**Evaluation only (default):** the actual uploaded fitted model predicts the test
records. Agents inspect the declared train/test data and propose repairs. The
report is marked `evaluation_only`; no repair is executed or certified.

**Also run repair experiments:** DataCourt also retrains fresh copies of the
uploaded configuration and compares interventions with that **refit baseline**.
The originally uploaded model's score appears separately. For these copies, unset
`random_state` values use the selected seed, `n_jobs` uses one CPU, and pipeline caching is disabled. The uploaded
fitted object remains unchanged. Training provenance cannot be proven from a model
file and CSVs, so that limitation is recorded in both modes.

For a ready-made example, run `python examples/export_upload_case.py`. Upload the
three files in `data/upload-example`, set target to `target`, and declare
`post_outcome_result` unavailable. The files are generated locally, not committed.
Uploaded file contents stay in memory on this local server and are not saved to GitHub.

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

The detective looks for training rows that match a test row on the features available at
prediction time, within a tiny tolerance (1e-6 in standardized units), so rounding noise
cannot hide a copy. It also measures how often training rows match *each other*. When
identical rows are rare, every cross-split match is treated as a copy. When they are
common (binary or categorical data), matches are only reported if they clearly exceed
that chance rate, and rows are never removed automatically, because only record IDs can
tell a copy from a different person with the same features.

The auditor reads supplied availability metadata and also screens every feature on its
own: a shallow tree trained on one feature is cross-validated on the training split, and
a balanced accuracy of 0.97 or more marks a suspected label proxy. The best single real
feature in the clean cases reaches about 0.84. Suspected proxies are tested by an extra
experiment but never dropped automatically; a person must confirm them.

The experiment agent retrains from scratch after each individual intervention and also
compares the test score with 5-fold cross-validation on the training data. A test score
far above cross-validation is reported as `optimistic_test_score`. The repair agent drops
declared unavailable columns and removes copied training rows.

The verifier runs two kinds of checks. Repair checks confirm the repair did its job (copies
removed, declared inputs gone, test records unchanged, rerun reproduces). Independent
checks look for evidence the repair cannot guarantee: overlap beyond chance, suspected
proxies, and agreement with cross-validation. Status is `passed`, `needs_review` (an
independent check failed), or `failed` (a repair check failed).

A lower final score can be a more honest estimate. With two simultaneous flaws, removing
one may leave the score unchanged because the other still reveals the answer.
Do not interpret every score decrease as proof of a cause.

## Repository map

```text
src/datacourt/cases.py       Synthetic cases and validated case schema
src/datacourt/agents.py      Inspection, intervention, training, verification
src/datacourt/workflow.py    Fixed-checklist orchestration and evidence report
src/datacourt/cli.py         Command-line demo and benchmark
src/datacourt/benchmark.py   Multi-seed runs with confidence intervals
src/datacourt/gui.py         Local server with actual workflow event streaming
src/datacourt/uploads.py     Inspected model loading and numeric CSV validation
src/datacourt/web/           Animated office, evidence notebooks, replay, result cards
tests/                      Clean controls, faults, repairs, reproducibility, CLI
docs/                       Architecture, evaluation plan, six-week roadmap
.github/workflows/tests.yml GitHub CI
```

## Limits

The demo supports finite numeric features and binary labels only. Overlap matching covers
exact and near-exact copies, not entities, groups, temporal leakage, or all data leakage.
Without record IDs it cannot remove copies from data where identical rows are common.
The proxy screen only finds single features that predict the label almost perfectly;
leaks spread across several features, or weaker proxies, can still pass. The
cross-validation check catches some of those, but only large effects on a 300-row test set.
Verification means the implemented checks passed, not that a model is universally valid.
Removing contaminated training rows is a benchmark intervention, not an unbiased
procedure for redesigning a real evaluation after viewing its holdout data.
Broader real-data adapters, additional fault types, LLM agents, and research comparisons remain planned.

See [architecture](docs/architecture.md), [evaluation](docs/evaluation.md), and
[roadmap](docs/roadmap.md). Generated reports and local data are ignored by Git.
