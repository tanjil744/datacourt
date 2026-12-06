# Evaluation protocol (planned)

## Question

Does adaptive selection of distinguishing experiments diagnose and repair known ML
flaws more efficiently than a single-agent investigator or a fixed-checklist team?
The current code supplies the first fixed-checklist baseline only.

## Cases

Start with clean controls and individual/combined seeded faults. Extend to preprocessing
leakage, group overlap, class imbalance with misleading accuracy, and time-dependent
features after implementing suitable checks. Ground-truth fault labels belong in the
benchmark harness, outside agent prompts and diagnostic inputs.

## Comparisons

1. Single agent with the same tools and compute budget.
2. Fixed-checklist multi-role workflow (current baseline).
3. Adaptive multi-agent workflow (planned).

Match models, datasets, seeds, tool availability, and training/evaluation budgets.
Reserve development cases for scheduler design and held-out cases for final comparisons.
For real benchmarks, retain an untouched outer holdout; do not select hypotheses or
repairs using that holdout. The synthetic demo's shared test set illustrates flaws,
and is not the final outer-holdout protocol.

## Outcomes

- Fault detection precision/recall and false-positive rate on clean cases.
- Correct repair rate and residual structural flaws.
- Experiments and model fits until correct diagnosis/verified repair.
- Wall time and LLM token/cost usage where applicable.
- Final performance on the untouched outer holdout, including balanced accuracy and F1.

Run multiple dataset and model seeds, report distributions and uncertainty, and
include failure cases. `datacourt benchmark` already does this for the baseline: each
scenario × model is repeated over seeds, with 95% t-intervals for scores and changes,
per-code finding rates, and the number of clean controls with any finding. Every test
metric also carries a bootstrap 95% interval over test records.

The first four scenarios were designed together with the first detectors, so detection on
them is not evidence of generality. The near-duplicate, undeclared-proxy and discrete clean
cases were added as checks the original detectors failed. New fault types should be
written before the detectors that target them, and kept in a held-out set. Compare ablations without debate, without adaptive scheduling,
and without verification. Do not call this project novel or better than prior methods
until a literature review and these comparisons support that claim.
