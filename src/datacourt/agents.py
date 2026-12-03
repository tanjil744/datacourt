"""Small, explicit agent roles. No LLM calls or arbitrary code execution."""

from dataclasses import asdict, dataclass, replace

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from datacourt.cases import Case

MODELS = ("logistic", "tree", "forest")


@dataclass(frozen=True)
class Finding:
    code: str
    agent: str
    evidence: dict
    explanation: str


def overlapping_train_mask(case: Case) -> np.ndarray:
    """Exact feature-row overlap only; labels are not used in matching."""
    test_rows = {tuple(row) for row in case.x_test}
    return np.array([tuple(row) in test_rows for row in case.x_train], dtype=bool)


class DataDetective:
    def inspect(self, case: Case) -> list[Finding]:
        count = int(overlapping_train_mask(case).sum())
        return [] if not count else [Finding(
            "train_test_overlap", "data_detective", {"training_rows": count},
            "Exact feature rows occur in both splits. This violates split independence; "
            "the score impact still needs an experiment.",
        )]


class MethodAuditor:
    def inspect(self, case: Case) -> list[Finding]:
        return [] if not case.unavailable_features else [Finding(
            "unavailable_features", "method_auditor",
            {"features": list(case.unavailable_features), "source": "availability metadata"},
            "The schema declares these inputs unavailable at prediction time. "
            "This check relies on supplied metadata, not automatic semantic discovery.",
        )]


def inspect(case: Case) -> list[Finding]:
    return DataDetective().inspect(case) + MethodAuditor().inspect(case)


class RepairAgent:
    def apply(self, case: Case, *, remove_overlap: bool, drop_unavailable: bool) -> Case:
        repaired = case
        if drop_unavailable:
            keep = [i for i, name in enumerate(case.features)
                    if name not in case.unavailable_features]
            if not keep:
                raise ValueError("Repair would remove every feature")
            repaired = replace(
                repaired, x_train=repaired.x_train[:, keep], x_test=repaired.x_test[:, keep],
                features=tuple(case.features[i] for i in keep), unavailable_features=(),
            )
        if remove_overlap:
            # Check after column removal too: a dropped column can reveal more overlap.
            keep_rows = ~overlapping_train_mask(repaired)
            repaired = replace(repaired, x_train=repaired.x_train[keep_rows],
                               y_train=repaired.y_train[keep_rows])
        return repaired


class ExperimentAgent:
    def __init__(self, template=None):
        self.template = template

    def evaluate(self, case: Case, model: str) -> dict:
        if self.template is not None:
            estimator = clone(self.template)
            # Refit copies are reproducible and keep CPU use local. The uploaded model is untouched.
            parameters = estimator.get_params(deep=True)
            estimator.set_params(**{key: case.seed for key, value in parameters.items()
                                    if key.split("__")[-1] == "random_state" and value is None})
            estimator.set_params(**{key: 1 for key, value in parameters.items()
                                    if key.split("__")[-1] == "n_jobs" and value is not None})
            # Uploaded pipeline cache paths must not cause local filesystem writes or cache reads.
            estimator.set_params(**{key: None for key in parameters if key.split("__")[-1] == "memory"})
        elif model == "logistic":
            estimator = make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=1000, random_state=case.seed))
        elif model == "tree":
            estimator = DecisionTreeClassifier(random_state=case.seed)
        elif model == "forest":
            estimator = RandomForestClassifier(n_estimators=100, random_state=case.seed, n_jobs=1)
        else:
            raise ValueError(f"Unknown model: {model}")
        estimator.fit(case.x_train, case.y_train)
        return self.evaluate_fitted(case, estimator)

    @staticmethod
    def evaluate_fitted(case: Case, estimator) -> dict:
        predictions = estimator.predict(case.x_test)
        if predictions.shape != case.y_test.shape or not set(np.unique(predictions)).issubset({0, 1}):
            raise ValueError("The model must predict one binary label (0 or 1) per test record")
        return {
            "accuracy": float(accuracy_score(case.y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(case.y_test, predictions)),
            "f1": float(f1_score(case.y_test, predictions, zero_division=0)),
            "training_rows": len(case.y_train), "test_rows": len(case.y_test),
            "feature_count": len(case.features),
        }


class VerificationAgent:
    def verify(self, original: Case, repaired: Case, model: str, expected: dict, evaluator=None) -> dict:
        remaining = inspect(repaired)
        same_test_rows = np.array_equal(original.y_test, repaired.y_test)
        retained = [original.features.index(name) for name in repaired.features]
        same_test_rows = same_test_rows and np.array_equal(
            original.x_test[:, retained], repaired.x_test)
        repeated = (evaluator or ExperimentAgent()).evaluate(repaired, model)
        reproducible = repeated == expected
        checks = {"no_exact_split_overlap": not overlapping_train_mask(repaired).any(),
                  "no_declared_unavailable_features": not repaired.unavailable_features,
                  "evaluation_rows_preserved": same_test_rows,
                  "rerun_matches": reproducible}
        checks = {key: bool(value) for key, value in checks.items()}
        return {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
                "remaining_findings": [asdict(item) for item in remaining],
                "scope": "Only the implemented checks passed; this is not general ML certification."}
