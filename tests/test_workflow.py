from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from datacourt.agents import RepairAgent, VerificationAgent, inspect, overlapping_train_mask
from datacourt.cases import SCENARIOS, make_case
from datacourt.workflow import investigate


@pytest.mark.parametrize("scenario,expected", [
    ("clean", set()), ("duplicates", {"train_test_overlap"}),
    ("target-leakage", {"unavailable_features"}),
    ("combined", {"train_test_overlap", "unavailable_features"}),
])
def test_fault_detection_and_clean_negative_control(scenario, expected):
    assert {f.code for f in inspect(make_case(scenario))} == expected


@pytest.mark.parametrize("model", ["logistic", "tree", "forest"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_end_to_end_repair(scenario, model):
    report = investigate(make_case(scenario), model)
    assert report["verification"]["status"] == "passed"
    metrics = report["experiments"][-1]["metrics"]
    assert metrics["training_rows"] == 700
    assert metrics["test_rows"] == 300
    assert metrics["feature_count"] == 10
    assert 0 <= metrics["balanced_accuracy"] <= 1
    if scenario == "clean":
        assert report["findings"] == []
    else:
        assert report["findings"]


def test_combined_faults_mask_individual_interventions():
    report = investigate(make_case("combined"))
    scores = {e["name"]: e["metrics"]["accuracy"] for e in report["experiments"]}
    assert scores["baseline"] == 1
    assert scores["remove_overlap"] == 1  # Outcome column still leaks the answer.
    assert scores["repaired"] < scores["baseline"]


def test_repair_preserves_test_population_and_input():
    original = make_case()
    before = original.x_train.copy()
    repaired = RepairAgent().apply(original, remove_overlap=True, drop_unavailable=True)
    np.testing.assert_array_equal(original.x_train, before)
    np.testing.assert_array_equal(repaired.y_test, original.y_test)
    np.testing.assert_array_equal(repaired.x_test, original.x_test[:, :10])
    assert not overlapping_train_mask(repaired).any()
    again = RepairAgent().apply(repaired, remove_overlap=True, drop_unavailable=True)
    np.testing.assert_array_equal(again.x_train, repaired.x_train)


def test_verifier_rejects_unrepaired_case():
    case = make_case()
    result = VerificationAgent().verify(case, case, "tree", {})
    assert result["status"] == "failed"
    assert not result["checks"]["no_exact_split_overlap"]
    assert not result["checks"]["no_declared_unavailable_features"]


def test_reproducible_evidence():
    assert investigate(make_case()) == investigate(make_case())


def test_agents_do_not_use_scenario_name_as_ground_truth():
    disguised = replace(make_case("combined"), name="clean")
    assert {f.code for f in inspect(disguised)} == {
        "train_test_overlap", "unavailable_features"}


def test_column_removal_can_reveal_overlap():
    case = make_case("target-leakage")
    x_train = case.x_train.copy()
    x_train[0, :-1] = case.x_test[0, :-1]
    x_train[0, -1] = 1 - case.x_test[0, -1]
    case = replace(case, x_train=x_train)
    assert not overlapping_train_mask(case).any()
    repaired = RepairAgent().apply(case, remove_overlap=True, drop_unavailable=True)
    assert len(repaired.y_train) == 699
    assert not overlapping_train_mask(repaired).any()


def test_invalid_case_and_model_are_rejected():
    with pytest.raises(ValueError):
        make_case("missing")
    with pytest.raises(ValueError):
        investigate(make_case(), "missing")
    with pytest.raises(ValueError):
        replace(make_case(), x_train=np.array([[np.nan]]))


def test_cli_writes_machine_readable_report(tmp_path):
    output = tmp_path / "nested" / "case.json"
    run = subprocess.run([sys.executable, "-m", "datacourt", "demo", "--output", str(output)],
                         check=True, capture_output=True, text=True)
    assert json.loads(output.read_text()) == json.loads(run.stdout)
    assert json.loads(run.stdout)["verification"]["status"] == "passed"
