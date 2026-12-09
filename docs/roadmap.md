# Six-week roadmap

| Week | Deliverable | Status |
| --- | --- | --- |
| 1 | Repository, scoped architecture, synthetic cases, deterministic baseline, tests | Initial implementation |
| 2 | Dataset/pipeline adapters and more seeded faults; clean negative controls | Planned |
| 3 | Typed hypotheses and LLM adapters; implement single-agent comparison | Planned |
| 4 | Budgeted experiment scheduler and evidence updates | Planned |
| 5 | Repeated-seed benchmark, comparisons, ablations, uncertainty | Planned |
| 6 | Demo interface, final report, presentation, reproducibility package | Planned |

An early local GUI is now implemented: the animated Agent Office streams actual
baseline events and supports evidence replay. The final research report, presentation,
and broader reproducibility package remain planned.

The initial upload adapter now accepts supported fitted sklearn models plus numeric
train/test CSVs, with evaluation-only and separate refit experiments. Character
movement and automatic labeled evidence playback are implemented in the local GUI.

A midpoint review found that the baseline relied on metadata for leakage, used exact
matching only, removed legitimate rows from discrete data, and verified mostly its own
postconditions. These are fixed: near-copy matching with a chance-rate comparison, a
label-proxy screen, a test-versus-CV check, two-tier verification with `needs_review`,
bootstrap intervals, a multi-seed benchmark, and three new scenarios.

Next implementation task: extend adapters to more preprocessing and data types,
capture stronger split provenance, and add an untouched outer evaluation set.
Keep commits focused and run `python -m pytest -q` before pushing.
