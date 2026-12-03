# Working on DataCourt

- Keep this a reproducible research project. Separate implemented behavior from proposals.
- The current scope is numeric tabular binary classification with scikit-learn.
- Never use scenario names or benchmark fault labels to select diagnoses or repairs.
- Fit preprocessing on training data only. Preserve evaluation provenance.
- Add regression tests for diagnostic behavior, including clean negative controls.
- Run `python -m pytest -q` and the combined-case CLI demo before committing changes.
- Keep local data, credentials, environments, and generated reports out of Git.
- Do not report adaptive scheduling or LLM agents as implemented until they work and are tested.
