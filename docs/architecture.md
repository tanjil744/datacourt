# Architecture

The baseline passes a validated `Case` through explicit roles. Detection uses the
case contents and metadata, never a scenario-name lookup. The generator's scenario
names are reported for humans; they are not inputs to diagnostic rules.

```mermaid
flowchart LR
    C[Case: split data and feature metadata] --> D[Data detective]
    C --> A[Method auditor]
    D --> H[Evidence and findings]
    A --> H
    H --> E[Fixed-checklist experiments]
    E --> R[Repair agent]
    R --> V[Verification agent]
    V --> J[JSON evidence report]
```

Experiments use the same model type, seed, and test records. Scaling for logistic
regression is fitted only inside its training pipeline. Each individual intervention
starts from the original case. The final intervention removes unavailable features
before checking overlap again, since column removal may expose additional duplicates.

The report separates structural evidence from measured score changes. A structural
flaw can exist without a score change, particularly when flaws mask each other.

Detection does not depend on metadata alone. Overlap uses nearest-neighbour matching in
training-standardized units (tolerance 1e-6) over the features available at prediction
time, and is compared with the within-training match rate so that naturally repeated
rows in discrete data are not mistaken for copies. A single-feature cross-validation
screen flags label proxies that the metadata does not declare. After the baseline, the
experiment agent compares the test score with cross-validation on the training split.

Verification has two tiers. Repair checks confirm that the repair did what it claims, and
can fail only if the repair is wrong. Independent checks (overlap beyond chance, suspected
proxies, test-versus-CV agreement) gather evidence the repair cannot guarantee; failing
one yields `needs_review` rather than `passed`. Heuristic findings such as suspected
proxies or copies in discrete data are reported for a person to decide, never fixed
silently.

## Local GUI

`datacourt gui` starts a loopback-only Python server. The browser POSTs a validated
scenario/model/seed configuration to `/api/run`. An optional workflow observer emits
newline-delimited JSON events immediately around actual operations, including findings,
experiment metrics, verification, and the final report. The regular terminal demo
uses the same workflow without an observer and retains the same report format.

The office characters and notebooks reflect those events. Replay is explicitly
labeled as recorded evidence and never runs another experiment. All visuals are
local SVG/CSS assets included in the Python wheel; there are no external font or
image requests. The server allows only known assets, rejects cross-origin run
requests, and admits one investigation at a time.

## Planned research extension

Add typed hypotheses and candidate experiments, with predicted outcomes under each
hypothesis. A scheduler will rank tests by expected disagreement reduction per unit
cost, update beliefs after observing results, and stop under a fixed budget. This
design is proposed, not implemented or validated. LLM providers should sit behind
an adapter and emit structured proposals; only allowlisted experiment functions
should execute. Agents should not run arbitrary generated Python.

## Uploaded-model cases

The bounded `/api/upload-run` route inspects skops types and validates two numeric
CSV splits before diagnosis. Only supported built-in classifiers and StandardScaler
pipelines are accepted. The sklearn Cython Tree type is specifically trusted; other
unknown types are rejected before construction. Pickle, joblib and uploaded Python
code are never executed. Files remain in memory and are not saved in the repository.

Evaluation-only runs score the supplied fitted model and propose changes. They use
`evaluation_only` status and never claim verified repairs. Optional refit experiments
clone the model configuration and compare with a separate refit baseline. The
original fitted state remains unchanged, and its training provenance is unverified.

Character animations respond to observed workflow stages. Automatic slow playback
is explicitly labeled as recorded evidence, rather than as ongoing computation.
