"""A fixed-checklist baseline, with intervention evidence recorded per case."""

from dataclasses import asdict
from importlib.metadata import version

from datacourt.agents import ExperimentAgent, RepairAgent, VerificationAgent, inspect
from datacourt.cases import Case


def investigate(case: Case, model: str = "tree") -> dict:
    findings = inspect(case)
    codes = {finding.code for finding in findings}
    overlap = "train_test_overlap" in codes
    unavailable = "unavailable_features" in codes
    experiments = []
    evaluator, repairer = ExperimentAgent(), RepairAgent()
    baseline = evaluator.evaluate(case, model)
    experiments.append({"name": "baseline", "interventions": [], "metrics": baseline})
    # Each individual intervention starts from the original case, keeping the same test set.
    for name, remove, drop in (("remove_overlap", True, False),
                               ("drop_unavailable", False, True)):
        if (remove and overlap) or (drop and unavailable):
            variant = repairer.apply(case, remove_overlap=remove, drop_unavailable=drop)
            metrics = evaluator.evaluate(variant, model)
            experiments.append({"name": name, "interventions": [name], "metrics": metrics,
                                "accuracy_delta_from_baseline": metrics["accuracy"] - baseline["accuracy"]})
    repaired = repairer.apply(case, remove_overlap=True, drop_unavailable=True)
    final = evaluator.evaluate(repaired, model)
    applied = (["drop_unavailable"] if unavailable else []) + (["remove_overlap"] if overlap else [])
    experiments.append({"name": "repaired", "interventions": applied, "metrics": final,
                        "accuracy_delta_from_baseline": final["accuracy"] - baseline["accuracy"]})
    verification = VerificationAgent().verify(case, repaired, model, final)
    return {
        "schema_version": 1, "case": case.name, "seed": case.seed, "model": model,
        "strategy": "fixed_checklist", "agents": ["data_detective", "method_auditor",
            "experiment_agent", "repair_agent", "verification_agent"],
        "environment": {name: version(name) for name in ("numpy", "scikit-learn", "datacourt")},
        "findings": [asdict(item) for item in findings], "experiments": experiments,
        "verification": verification,
        "interpretation": "A score decrease measures the effect of the intervention in this "
            "synthetic case. No decrease does not rule out a structural flaw: another flaw may "
            "mask it. Repairs can also remove training data. No general causal claim is made.",
    }
