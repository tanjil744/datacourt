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

Next implementation task: define a real-data case adapter with explicit target,
feature availability, split provenance, and an untouched outer evaluation set.
Keep commits focused and run `python -m pytest -q` before pushing.
