"""Small, explicit agent roles. No LLM calls or arbitrary code execution."""

from dataclasses import asdict, dataclass, replace
from math import sqrt

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from datacourt.cases import Case

MODELS = ("logistic", "tree", "forest")

# Rows closer than this, in training-standardized units, count as the same record.
# It catches exact copies and copies with tiny numeric perturbations (rounding, 1e-9 noise).
OVERLAP_TOLERANCE = 1e-6
# Cross-split matches are only treated as copied records when the within-training match
# rate is below this level. Above it, identical feature rows occur naturally (discrete data).
CHANCE_RATE_FOR_REMOVAL = 0.01
# A single feature reaching this cross-validated balanced accuracy is a suspected label proxy.
# On the clean synthetic cases (seeds 0-14), the best single feature reaches 0.835.
PROXY_THRESHOLD = 0.97
BOOTSTRAP_RESAMPLES = 1000


@dataclass(frozen=True)
class Finding:
    code: str
    agent: str
    evidence: dict
    explanation: str


def available_columns(case: Case) -> list[int]:
    return [i for i, name in enumerate(case.features) if name not in case.unavailable_features]


def _near_matches(rows: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """True for each row with a reference row within OVERLAP_TOLERANCE."""
    if not len(rows) or not len(reference):
        return np.zeros(len(rows), dtype=bool)
    distances, _ = NearestNeighbors(n_neighbors=1).fit(reference).kneighbors(rows)
    return distances[:, 0] <= OVERLAP_TOLERANCE


def _standardized(case: Case) -> tuple[np.ndarray, np.ndarray]:
    """Available columns, scaled with training statistics so the tolerance is unit-free."""
    columns = available_columns(case)
    train, test = case.x_train[:, columns], case.x_test[:, columns]
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1.0
    return (train - mean) / scale, (test - mean) / scale


def overlapping_train_mask(case: Case) -> np.ndarray:
    """Training rows matching a test row on the features available at prediction time.

    Declared-unavailable columns are ignored, so they cannot hide a copied record.
    Labels are not used in matching.
    """
    train, test = _standardized(case)
    return _near_matches(train, test)


def chance_overlap_rate(case: Case) -> float:
    """How often training rows match other training rows when split like train/test.

    If identical feature rows occur naturally (for example, binary features), cross-split
    matches are expected even without any copying, and this rate is high.
    """
    train, _ = _standardized(case)
    size = min(len(case.y_test), len(train) // 2)
    if size < 1:
        return 0.0
    order = np.random.default_rng(case.seed).permutation(len(train))
    return float(_near_matches(train[order[size:]], train[order[:size]]).mean())


def assess_overlap(case: Case) -> dict:
    mask = overlapping_train_mask(case)
    count, rows = int(mask.sum()), len(mask)
    rate, chance = count / rows, chance_overlap_rate(case)
    if chance < CHANCE_RATE_FOR_REMOVAL:
        # Feature rows almost never repeat in this data, so any cross-split match is a copy.
        exceeds = count > 0
    else:
        # Repeats are common; only an excess over the chance rate points to copying.
        margin = max(0.01, 3 * sqrt(chance * (1 - chance) / rows))
        exceeds = rate > chance + margin
    kept_labels = case.y_train[~mask]
    removable = (exceeds and chance < CHANCE_RATE_FOR_REMOVAL
                 and len(np.unique(kept_labels)) == 2)
    return {"mask": mask, "training_rows": count, "observed_rate": round(rate, 6),
            "chance_rate": round(chance, 6), "exceeds_chance": bool(exceeds),
            "removable": bool(removable)}


class DataDetective:
    def inspect(self, case: Case) -> list[Finding]:
        overlap = assess_overlap(case)
        if not overlap["exceeds_chance"]:
            return []
        evidence = {key: value for key, value in overlap.items() if key != "mask"}
        evidence["tolerance"] = OVERLAP_TOLERANCE
        if overlap["removable"]:
            note = ("Training rows match test rows far more often than training rows match each "
                    "other, so they are most likely copied records. This violates split "
                    "independence; the score impact still needs an experiment.")
        else:
            note = ("Training rows match test rows more often than expected by chance, but identical "
                    "feature rows are also common within the training data. Matching on features "
                    "alone cannot tell copies from distinct records here, so no rows are removed "
                    "automatically. Deduplicate using record identifiers.")
        return [Finding("train_test_overlap", "data_detective", evidence, note)]


def single_feature_scores(case: Case) -> dict[str, float]:
    """Cross-validated balanced accuracy of a shallow tree on each available feature alone."""
    counts = np.bincount(case.y_train.astype(int), minlength=2)
    folds = int(min(5, counts.min()))
    if folds < 2:
        return {}
    splitter = StratifiedKFold(folds, shuffle=True, random_state=case.seed)
    scores = {}
    for index in available_columns(case):
        scores[case.features[index]] = float(cross_val_score(
            DecisionTreeClassifier(max_depth=3, random_state=case.seed),
            case.x_train[:, [index]], case.y_train, cv=splitter,
            scoring="balanced_accuracy").mean())
    return scores


def suspected_proxies(case: Case) -> dict[str, float]:
    return {name: round(score, 4) for name, score in single_feature_scores(case).items()
            if score >= PROXY_THRESHOLD}


class MethodAuditor:
    def inspect(self, case: Case) -> list[Finding]:
        findings = [] if not case.unavailable_features else [Finding(
            "unavailable_features", "method_auditor",
            {"features": list(case.unavailable_features), "source": "availability metadata"},
            "The schema declares these inputs unavailable at prediction time.",
        )]
        proxies = suspected_proxies(case)
        if proxies:
            findings.append(Finding(
                "suspected_target_proxy", "method_auditor",
                {"features": proxies, "threshold": PROXY_THRESHOLD,
                 "source": "single-feature cross-validation on training data"},
                "Each listed feature predicts the label almost perfectly on its own. This is typical "
                "of an outcome recorded after the fact or a label-derived column. It is a suspicion, "
                "not proof: confirm whether the feature exists at prediction time, then declare it "
                "unavailable or keep it.",
            ))
        return findings


def inspect(case: Case) -> list[Finding]:
    return DataDetective().inspect(case) + MethodAuditor().inspect(case)


class RepairAgent:
    def apply(self, case: Case, *, remove_overlap: bool, drop_unavailable: bool,
              drop_features: tuple[str, ...] = ()) -> Case:
        repaired = case
        dropped = set(drop_features) | (set(case.unavailable_features) if drop_unavailable else set())
        if dropped:
            keep = [i for i, name in enumerate(case.features) if name not in dropped]
            if not keep:
                raise ValueError("Repair would remove every feature")
            repaired = replace(
                repaired, x_train=repaired.x_train[:, keep], x_test=repaired.x_test[:, keep],
                features=tuple(case.features[i] for i in keep),
                unavailable_features=tuple(name for name in case.unavailable_features
                                           if name not in dropped),
            )
        if remove_overlap:
            # Check after column removal too: a dropped column can reveal more overlap.
            overlap = assess_overlap(repaired)
            if overlap["removable"]:
                keep_rows = ~overlap["mask"]
                repaired = replace(repaired, x_train=repaired.x_train[keep_rows],
                                   y_train=repaired.y_train[keep_rows])
        return repaired


def optimism_tolerance(test_score: float, test_rows: int) -> float:
    """Allowed excess of the test score over the cross-validated score before flagging it.

    Three standard errors of the test estimate, at least 0.05. On clean synthetic cases
    (seeds 0-14, all three models) the largest observed excess was 0.038.
    """
    return max(0.05, 3 * sqrt(test_score * (1 - test_score) / test_rows))


class ExperimentAgent:
    def __init__(self, template=None):
        self.template = template

    def build(self, case: Case, model: str):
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
            return estimator
        if model == "logistic":
            return make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=1000, random_state=case.seed))
        if model == "tree":
            return DecisionTreeClassifier(random_state=case.seed)
        if model == "forest":
            return RandomForestClassifier(n_estimators=100, random_state=case.seed, n_jobs=1)
        raise ValueError(f"Unknown model: {model}")

    def evaluate(self, case: Case, model: str) -> dict:
        estimator = self.build(case, model)
        estimator.fit(case.x_train, case.y_train)
        return self.evaluate_fitted(case, estimator)

    def cross_validate(self, case: Case, model: str) -> float | None:
        """Mean balanced accuracy from stratified CV on the training split only."""
        counts = np.bincount(case.y_train.astype(int), minlength=2)
        folds = int(min(5, counts.min()))
        if folds < 2:
            return None
        splitter = StratifiedKFold(folds, shuffle=True, random_state=case.seed)
        return float(cross_val_score(self.build(case, model), case.x_train, case.y_train,
                                     cv=splitter, scoring="balanced_accuracy").mean())

    def optimism_check(self, case: Case, model: str, metrics: dict) -> dict:
        cv = self.cross_validate(case, model)
        test = metrics["balanced_accuracy"]
        tolerance = optimism_tolerance(test, metrics["test_rows"])
        return {"test_balanced_accuracy": test,
                "cv_balanced_accuracy": None if cv is None else round(cv, 6),
                "tolerance": round(tolerance, 6),
                "consistent": cv is None or test - cv <= tolerance}

    @staticmethod
    def evaluate_fitted(case: Case, estimator) -> dict:
        predictions = estimator.predict(case.x_test)
        if predictions.shape != case.y_test.shape or not set(np.unique(predictions)).issubset({0, 1}):
            raise ValueError("The model must predict one binary label (0 or 1) per test record")
        # Percentile bootstrap over test records: uncertainty from the finite test set only.
        rng = np.random.default_rng(case.seed)
        samples = rng.integers(0, len(predictions), size=(BOOTSTRAP_RESAMPLES, len(predictions)))
        correct = (predictions == case.y_test).astype(float)[samples]
        truth = case.y_test[samples]
        accuracy_draws = correct.mean(axis=1)
        recalls = []
        for label in (0, 1):
            members = (truth == label)
            counts = members.sum(axis=1)
            recalls.append(np.where(counts > 0, (correct * members).sum(axis=1) / np.maximum(counts, 1), np.nan))
        # A resample missing one class uses the other class's recall, matching sklearn's behaviour.
        balanced_draws = np.nanmean(np.vstack(recalls), axis=0)

        def interval(draws):
            low, high = np.percentile(draws, [2.5, 97.5])
            return [round(float(low), 6), round(float(high), 6)]

        return {
            "accuracy": float(accuracy_score(case.y_test, predictions)),
            "accuracy_ci95": interval(accuracy_draws),
            "balanced_accuracy": float(balanced_accuracy_score(case.y_test, predictions)),
            "balanced_accuracy_ci95": interval(balanced_draws),
            "f1": float(f1_score(case.y_test, predictions, zero_division=0)),
            "training_rows": len(case.y_train), "test_rows": len(case.y_test),
            "feature_count": len(case.features),
        }


def metric_deltas(metrics: dict, baseline: dict) -> dict:
    return {name: metrics[name] - baseline[name] for name in ("accuracy", "balanced_accuracy", "f1")}


# Invariants the repair is responsible for. A failure here means the repair did not work.
HARD_CHECKS = ("removable_overlap_removed", "no_declared_unavailable_features",
               "evaluation_rows_preserved", "rerun_matches")
# Independent evidence that the repair cannot guarantee. A failure here needs human review.
REVIEW_CHECKS = ("no_overlap_beyond_chance", "no_suspected_target_proxies",
                 "test_score_consistent_with_cross_validation")


class VerificationAgent:
    def verify(self, original: Case, repaired: Case, model: str, expected: dict, evaluator=None) -> dict:
        evaluator = evaluator or ExperimentAgent()
        remaining = inspect(repaired)
        overlap = assess_overlap(repaired)
        same_test_rows = np.array_equal(original.y_test, repaired.y_test)
        retained = [original.features.index(name) for name in repaired.features]
        same_test_rows = same_test_rows and np.array_equal(
            original.x_test[:, retained], repaired.x_test)
        repeated = evaluator.evaluate(repaired, model)
        optimism = evaluator.optimism_check(repaired, model, repeated)
        checks = {"removable_overlap_removed": not overlap["removable"],
                  "no_declared_unavailable_features": not repaired.unavailable_features,
                  "evaluation_rows_preserved": same_test_rows,
                  "rerun_matches": repeated == expected,
                  "no_overlap_beyond_chance": not overlap["exceeds_chance"],
                  "no_suspected_target_proxies": not any(
                      item.code == "suspected_target_proxy" for item in remaining),
                  "test_score_consistent_with_cross_validation": optimism["consistent"]}
        checks = {key: bool(value) for key, value in checks.items()}
        if not all(checks[key] for key in HARD_CHECKS):
            status = "failed"
        elif not all(checks[key] for key in REVIEW_CHECKS):
            status = "needs_review"
        else:
            status = "passed"
        return {"status": status, "checks": checks,
                "hard_checks": list(HARD_CHECKS), "review_checks": list(REVIEW_CHECKS),
                "cross_validation": optimism,
                "remaining_findings": [asdict(item) for item in remaining],
                "scope": "Only the implemented checks ran. Hard checks confirm the repair; review "
                         "checks are independent evidence. This is not general ML certification."}
