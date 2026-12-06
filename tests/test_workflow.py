from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from datacourt.agents import (RepairAgent, VerificationAgent, assess_overlap, inspect,
                              overlapping_train_mask)
from datacourt.cases import Case, SCENARIOS, make_case
from datacourt.workflow import investigate

EXPECTED = {
    "clean": set(), "clean-discrete": set(),
    "duplicates": {"train_test_overlap"}, "near-duplicates": {"train_test_overlap"},
    "target-leakage": {"unavailable_features"},
    "combined": {"train_test_overlap", "unavailable_features"},
    "undeclared-proxy": {"suspected_target_proxy"},
}
STATUS = {scenario: "passed" for scenario in SCENARIOS} | {"undeclared-proxy": "needs_review"}


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_fault_detection_and_clean_negative_controls(scenario):
    assert {f.code for f in inspect(make_case(scenario))} == EXPECTED[scenario]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("scenario", ["clean", "clean-discrete"])
def test_clean_controls_raise_no_inspection_findings_across_seeds(scenario, seed):
    assert inspect(make_case(scenario, seed)) == []


@pytest.mark.parametrize("model", ["logistic", "tree", "forest"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_end_to_end_repair(scenario, model):
    report = investigate(make_case(scenario), model)
    assert report["verification"]["status"] == STATUS[scenario]
    metrics = report["experiments"][-1]["metrics"]
    assert metrics["training_rows"] == 700
    assert metrics["test_rows"] == 300
    assert metrics["feature_count"] == (11 if scenario == "undeclared-proxy" else 10)
    low, high = metrics["balanced_accuracy_ci95"]
    assert 0 <= low <= metrics["balanced_accuracy"] <= high <= 1
    if scenario in ("clean", "clean-discrete"):
        assert report["findings"] == []
        assert report["needs_human_review"] == []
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
    assert not result["checks"]["removable_overlap_removed"]
    assert not result["checks"]["no_declared_unavailable_features"]


def test_reproducible_evidence():
    assert investigate(make_case()) == investigate(make_case())


def test_agents_do_not_use_scenario_name_as_ground_truth():
    disguised = replace(make_case("combined"), name="clean")
    assert {f.code for f in inspect(disguised)} == {
        "train_test_overlap", "unavailable_features"}


def test_unavailable_columns_cannot_hide_overlap():
    case = make_case("target-leakage")
    x_train = case.x_train.copy()
    x_train[0, :-1] = case.x_test[0, :-1]
    x_train[0, -1] = 1 - case.x_test[0, -1]
    case = replace(case, x_train=x_train)
    assert overlapping_train_mask(case).sum() == 1
    repaired = RepairAgent().apply(case, remove_overlap=True, drop_unavailable=True)
    assert len(repaired.y_train) == 699
    assert not overlapping_train_mask(repaired).any()


def test_undeclared_leak_is_flagged_but_not_silently_dropped():
    case = make_case("target-leakage")
    case = replace(case, unavailable_features=())  # Same leak, missing from metadata.
    report = investigate(case, "tree")
    finding = next(f for f in report["findings"] if f["code"] == "suspected_target_proxy")
    assert list(finding["evidence"]["features"]) == ["post_outcome_result"]
    names = [e["name"] for e in report["experiments"]]
    assert "drop_suspected_proxies" in names
    assert report["verification"]["status"] == "needs_review"
    assert report["needs_human_review"]


def test_near_duplicates_are_detected_and_removed():
    case = make_case("near-duplicates")
    assert not any(tuple(row) in {tuple(t) for t in case.x_test} for row in case.x_train)
    assert overlapping_train_mask(case).sum() == 120
    assert len(RepairAgent().apply(case, remove_overlap=True, drop_unavailable=True).y_train) == 700


@pytest.mark.parametrize("features", [4, 8])
def test_discrete_features_never_delete_legitimate_training_rows(features):
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2, size=(1000, features)).astype(float)
    y = (x[:, 0] + rng.random(1000) > 1.2).astype(int)
    case = Case("binary", 1, x[:700], x[700:], y[:700], y[700:],
                tuple(f"f{i}" for i in range(features)))
    assert assess_overlap(case)["chance_rate"] > 0.5
    assert not assess_overlap(case)["exceeds_chance"]
    report = investigate(case, "tree")  # Previously deleted every row and crashed.
    assert report["experiments"][-1]["metrics"]["training_rows"] == 700
    assert report["verification"]["status"] == "passed"


def test_copied_records_in_discrete_data_are_reported_without_unsafe_removal():
    rng = np.random.default_rng(2)
    x = rng.integers(0, 2, size=(1000, 10)).astype(float)
    y = (x[:, 0] + rng.random(1000) > 1.2).astype(int)
    # 200 test records copied into training: more matches than chance, but repeats are common.
    x_train, y_train = np.concatenate((x[:700], x[700:900])), np.concatenate((y[:700], y[700:900]))
    case = Case("copied-discrete", 2, x_train, x[700:], y_train, y[700:],
                tuple(f"f{i}" for i in range(10)))
    overlap = assess_overlap(case)
    assert overlap["exceeds_chance"] and not overlap["removable"]
    report = investigate(case, "tree")
    assert report["experiments"][-1]["metrics"]["training_rows"] == 900
    assert report["verification"]["status"] == "needs_review"
    assert any("record identifiers" in item for item in report["needs_human_review"])


def test_optimistic_test_score_is_reported():
    report = investigate(make_case("duplicates", 1), "tree")
    finding = next(f for f in report["findings"] if f["code"] == "optimistic_test_score")
    evidence = finding["evidence"]
    assert evidence["test_balanced_accuracy"] - evidence["cv_balanced_accuracy"] > evidence["tolerance"]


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


def test_cli_exit_code_signals_review(tmp_path):
    run = subprocess.run([sys.executable, "-m", "datacourt", "demo", "--scenario", "undeclared-proxy",
                          "--model", "logistic"], capture_output=True, text=True)
    assert run.returncode == 2


def test_benchmark_summarizes_seeds(tmp_path):
    output = tmp_path / "bench.json"
    subprocess.run([sys.executable, "-m", "datacourt", "benchmark", "--scenarios", "clean", "duplicates",
                    "--models", "tree", "--seeds", "0-2", "--output", str(output)],
                   check=True, capture_output=True, text=True)
    result = json.loads(output.read_text())
    rows = {row["scenario"]: row for row in result["results"]}
    assert rows["clean"]["finding_rate"] == {}
    assert rows["duplicates"]["finding_rate"]["train_test_overlap"] == 1
    low, high = rows["duplicates"]["change"]["ci95"]
    assert high < 0
    assert result["clean_controls_with_any_finding"] == "0 of 1"
