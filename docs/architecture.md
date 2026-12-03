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
Verification reruns training and checks invariants; it is scoped to these rules.

## Planned research extension

Add typed hypotheses and candidate experiments, with predicted outcomes under each
hypothesis. A scheduler will rank tests by expected disagreement reduction per unit
cost, update beliefs after observing results, and stop under a fixed budget. This
design is proposed, not implemented or validated. LLM providers should sit behind
an adapter and emit structured proposals; only allowlisted experiment functions
should execute. Agents should not run arbitrary generated Python.
