"""A fixed-checklist baseline, with intervention evidence recorded per case."""

from dataclasses import asdict
from importlib.metadata import version
from typing import Callable

from datacourt.agents import DataDetective, MethodAuditor, ExperimentAgent, RepairAgent, VerificationAgent
from datacourt.cases import Case


def investigate(case: Case, model: str = "tree", on_event: Callable[[dict], None] | None = None) -> dict:
    """Run the baseline; observers receive evidence only as each real operation completes."""
    sequence = 0

    def emit(agent, state, message, **data):
        nonlocal sequence
        sequence += 1
        if on_event is not None:
            on_event({"sequence": sequence, "agent": agent, "state": state,
                      "message": message, "data": data})

    emit("data_detective", "working", "Checking exact feature rows across the two splits.")
    findings = DataDetective().inspect(case)
    emit("data_detective", "done", "Split inspection complete.",
         findings=[asdict(item) for item in findings])
    emit("method_auditor", "working", "Reviewing feature availability at prediction time.")
    method_findings = MethodAuditor().inspect(case)
    findings.extend(method_findings)
    emit("method_auditor", "done", "Feature availability review complete.",
         findings=[asdict(item) for item in method_findings])
    codes = {finding.code for finding in findings}
    overlap = "train_test_overlap" in codes
    unavailable = "unavailable_features" in codes
    experiments = []
    evaluator, repairer = ExperimentAgent(), RepairAgent()
    emit("experiment_agent", "working", "Training the original pipeline.")
    baseline = evaluator.evaluate(case, model)
    experiments.append({"name": "baseline", "interventions": [], "metrics": baseline})
    emit("experiment_agent", "result", "Original pipeline evaluated.", experiment=experiments[-1])
    # Each individual intervention starts from the original case, keeping the same test set.
    for name, remove, drop in (("remove_overlap", True, False),
                               ("drop_unavailable", False, True)):
        if (remove and overlap) or (drop and unavailable):
            emit("experiment_agent", "working", f"Testing intervention: {name.replace('_', ' ')}.")
            variant = repairer.apply(case, remove_overlap=remove, drop_unavailable=drop)
            metrics = evaluator.evaluate(variant, model)
            experiments.append({"name": name, "interventions": [name], "metrics": metrics,
                                "accuracy_delta_from_baseline": metrics["accuracy"] - baseline["accuracy"]})
            emit("experiment_agent", "result", "Controlled intervention evaluated.", experiment=experiments[-1])
    emit("experiment_agent", "done", "All individual experiments are complete.")
    emit("repair_agent", "working", "Removing unavailable features and overlapping training records.")
    repaired = repairer.apply(case, remove_overlap=True, drop_unavailable=True)
    final = evaluator.evaluate(repaired, model)
    applied = (["drop_unavailable"] if unavailable else []) + (["remove_overlap"] if overlap else [])
    experiments.append({"name": "repaired", "interventions": applied, "metrics": final,
                        "accuracy_delta_from_baseline": final["accuracy"] - baseline["accuracy"]})
    emit("repair_agent", "done", "Repaired pipeline evaluated.", experiment=experiments[-1])
    emit("verification_agent", "working", "Checking the repair and rerunning training independently.")
    verification = VerificationAgent().verify(case, repaired, model, final)
    emit("verification_agent", "done", "Verification complete.", verification=verification)
    report = {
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
    emit("office", "complete", "Investigation complete.", report=report)
    return report
