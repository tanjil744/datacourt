"""Synthetic cases with hidden fault labels kept outside agent inputs."""

from dataclasses import dataclass, replace

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Case:
    name: str
    seed: int
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    features: tuple[str, ...]
    unavailable_features: tuple[str, ...] = ()

    def __post_init__(self):
        for x, y in ((self.x_train, self.y_train), (self.x_test, self.y_test)):
            if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or not len(y):
                raise ValueError("Each split needs a non-empty feature matrix and aligned labels")
            if not x.shape[1] or x.shape[1] != len(self.features) or not np.isfinite(x).all():
                raise ValueError("Features must match the schema and contain finite numeric values")
            if not set(np.unique(y)).issubset({0, 1}):
                raise ValueError("This milestone supports binary labels 0 and 1")
        if len(np.unique(self.y_train)) != 2:
            raise ValueError("Training data must contain both classes")
        if len(set(self.features)) != len(self.features):
            raise ValueError("Feature names must be unique")
        if not set(self.unavailable_features).issubset(self.features):
            raise ValueError("Unavailable features must exist in the schema")


# The first four inject exactly what the detectors were first built for. The last three
# were added after review: a perturbed copy, an undeclared leak, and a clean control with
# naturally repeated feature rows, where exact matching used to raise false alarms.
SCENARIOS = ("clean", "duplicates", "target-leakage", "combined",
             "near-duplicates", "undeclared-proxy", "clean-discrete")
CLEAN_SCENARIOS = ("clean", "clean-discrete")


def make_case(scenario: str = "combined", seed: int = 42) -> Case:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    x, y = make_classification(
        n_samples=1000, n_features=10, n_informative=5, n_redundant=2,
        class_sep=0.8, flip_y=0.08, random_state=seed,
    )
    if scenario == "clean-discrete":
        # Binary indicators: distinct records often share the same feature vector.
        x = (x > 0).astype(float)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, stratify=y, random_state=seed,
    )
    case = Case(scenario, seed, x_train, x_test, y_train, y_test,
                tuple(f"feature_{i}" for i in range(x.shape[1])))
    if scenario in ("target-leakage", "combined"):
        # Intentionally invalid feature: only available after observing the outcome.
        case = replace(
            case,
            x_train=np.column_stack((case.x_train, case.y_train)),
            x_test=np.column_stack((case.x_test, case.y_test)),
            features=(*case.features, "post_outcome_result"),
            unavailable_features=("post_outcome_result",),
        )
    if scenario == "undeclared-proxy":
        # Same kind of leak, but noisy, innocently named, and missing from the metadata.
        rng = np.random.default_rng(seed)
        case = replace(
            case,
            x_train=np.column_stack((case.x_train, case.y_train + rng.normal(0, 0.05, len(case.y_train)))),
            x_test=np.column_stack((case.x_test, case.y_test + rng.normal(0, 0.05, len(case.y_test)))),
            features=(*case.features, "account_status"),
        )
    if scenario in ("duplicates", "combined", "near-duplicates"):
        # Contaminate training with test records; keep the evaluation set fixed.
        copies = case.x_test[:120]
        if scenario == "near-duplicates":
            # Tiny perturbation, as from re-export or float rounding. Exact matching misses it.
            copies = copies + np.random.default_rng(seed).normal(0, 1e-9, copies.shape)
        case = replace(
            case,
            x_train=np.concatenate((case.x_train, copies)),
            y_train=np.concatenate((case.y_train, case.y_test[:120])),
        )
    return case
