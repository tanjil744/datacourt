"""A fixed-checklist baseline, with intervention evidence recorded per case."""

from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from typing import Callable

from datacourt.agents import (DataDetective, ExperimentAgent, Finding, MethodAuditor, RepairAgent,
                              VerificationAgent, metric_deltas)
from datacourt.cases import Case


def versions(*names: str) -> dict:
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = "not installed"
    return found


def review_items(findings: list[Finding]) -> list[str]:
    """Problems the automatic repair does not fix; a person has to decide."""
    items = []
    for finding in findings:
        if finding.code == "suspected_target_proxy":
            items.append("Confirm whether these features exist at prediction time: "
                         + ", ".join(finding.evidence["features"]))
        elif finding.code == "train_test_overlap" and not finding.evidence["removable"]:
            items.append("Deduplicate the split using record identifiers; feature matching alone "
                         "cannot separate copies from distinct records in this data.")
        elif finding.code == "optimistic_test_score":
            items.append("The test score is well above cross-validation on the training data. Look "
                         "for leakage the detectors do not cover (near copies, groups, time).")
    return items


def investigate(case: Case, model: str = "tree", on_event: Callable[[dict], None] | None = None,
                *, estimator=None, upload_metadata=None, retrain=True) -> dict:
    """Run the baseline; observers receive evidence only as each real operation completes."""
    sequence = 0

    def emit(agent, state, message, **data):
        nonlocal sequence
        sequence += 1
        if on_event is not None:
            on_event({"sequence": sequence, "agent": agent, "state": state,
                      "message": message, "data": data})

    emit("data_detective", "working", "Checking for copied records across the two splits.")
    findings = DataDetective().inspect(case)
    emit("data_detective", "done", "Split inspection complete.",
         findings=[asdict(item) for item in findings])
    emit("method_auditor", "working", "Reviewing feature availability and screening for label proxies.")
    method_findings = MethodAuditor().inspect(case)
    findings.extend(method_findings)
    emit("method_auditor", "done", "Feature review complete.",
         findings=[asdict(item) for item in method_findings])
    by_code = {finding.code: finding for finding in findings}
    overlap = "train_test_overlap" in by_code and by_code["train_test_overlap"].evidence["removable"]
    unavailable = "unavailable_features" in by_code
    proxies = tuple(by_code["suspected_target_proxy"].evidence["features"]) if (
        "suspected_target_proxy" in by_code) else ()
    experiments = []
    evaluator, repairer = ExperimentAgent(estimator), RepairAgent()
    uploaded_evaluation = None
    if estimator is not None:
        emit("experiment_agent", "working", "Evaluating the uploaded fitted model without changing it.")
        uploaded_evaluation = {"name": "uploaded", "interventions": [],
                               "metrics": evaluator.evaluate_fitted(case, estimator)}
        emit("experiment_agent", "result", "Uploaded model evaluated on your test records.", experiment=uploaded_evaluation)
        if not retrain:
            emit("experiment_agent", "done", "Evaluation-only run: no model was retrained.")
            emit("repair_agent", "working", "Preparing a repair proposal from the observed data flaws.")
            proposal = (["Remove declared unavailable inputs"] if unavailable else []) + (
                ["Remove training rows copied from the test split"] if overlap else []) + review_items(findings)
            emit("repair_agent", "done", "Repair proposal only; no repair has been executed.", proposal=proposal)
            emit("verification_agent", "working", "Checking that repeated inference produces the same metrics.")
            repeated = evaluator.evaluate_fitted(case, estimator)
            verification = {"status": "evaluation_only", "checks": {
                "rerun_matches": repeated == uploaded_evaluation["metrics"]},
                "remaining_findings": [asdict(item) for item in findings],
                "scope": "Inference was checked. Model training provenance and repairs were not verified."}
            emit("verification_agent", "done", "Evaluation reviewed. Repair verification was not run.", verification=verification)
            report = {"schema_version": 2, "case": case.name, "seed": case.seed,
                      "model": model, "strategy": "uploaded_evaluation_only",
                      "environment": versions("numpy", "scikit-learn", "skops", "datacourt"),
                      "input_type": "uploaded", "upload": upload_metadata,
                      "findings": [asdict(item) for item in findings], "experiments": [uploaded_evaluation],
                      "repair_proposal": proposal, "verification": verification,
                      "interpretation": "Metrics use the fitted model as uploaded. The supplied training CSV "
                      "is audited as declared; its relationship to the original model cannot be proven."}
            emit("office", "complete", "Uploaded-model evaluation complete.", report=report)
            return report
    emit("experiment_agent", "working", "Training the original pipeline.")
    baseline = evaluator.evaluate(case, model)
    experiments.append({"name": "baseline", "interventions": [], "metrics": baseline})
    emit("experiment_agent", "result", "Original pipeline evaluated.", experiment=experiments[-1])
    emit("experiment_agent", "working", "Comparing the test score with cross-validation on training data.")
    optimism = evaluator.optimism_check(case, model, baseline)
    if not optimism["consistent"]:
        finding = Finding(
            "optimistic_test_score", "experiment_agent", optimism,
            "The test score exceeds cross-validated performance on the training data by more than "
            "the test set's sampling error allows. Something may connect the test records to "
            "training that the other checks did not find.")
        findings.append(finding)
        emit("experiment_agent", "done", "Test score is suspiciously high.", findings=[asdict(finding)])
    # Each individual intervention starts from the original case, keeping the same test set.
    for name, applies, options in (
            ("remove_overlap", overlap, {"remove_overlap": True, "drop_unavailable": False}),
            ("drop_unavailable", unavailable, {"remove_overlap": False, "drop_unavailable": True}),
            ("drop_suspected_proxies", bool(proxies),
             {"remove_overlap": False, "drop_unavailable": False, "drop_features": proxies})):
        if applies:
            emit("experiment_agent", "working", f"Testing intervention: {name.replace('_', ' ')}.")
            variant = repairer.apply(case, **options)
            metrics = evaluator.evaluate(variant, model)
            experiments.append({"name": name, "interventions": [name], "metrics": metrics,
                                "accuracy_delta_from_baseline": metrics["accuracy"] - baseline["accuracy"],
                                "deltas_from_baseline": metric_deltas(metrics, baseline)})
            emit("experiment_agent", "result", "Controlled intervention evaluated.", experiment=experiments[-1])
    emit("experiment_agent", "done", "All individual experiments are complete.")
    emit("repair_agent", "working", "Removing declared unavailable features and copied training records.")
    repaired = repairer.apply(case, remove_overlap=True, drop_unavailable=True)
    final = evaluator.evaluate(repaired, model)
    applied = (["drop_unavailable"] if unavailable else []) + (
        ["remove_overlap"] if len(repaired.y_train) < len(case.y_train) else [])
    experiments.append({"name": "repaired", "interventions": applied, "metrics": final,
                        "accuracy_delta_from_baseline": final["accuracy"] - baseline["accuracy"],
                        "deltas_from_baseline": metric_deltas(final, baseline)})
    emit("repair_agent", "done", "Repaired pipeline evaluated.", experiment=experiments[-1])
    emit("verification_agent", "working", "Checking the repair and gathering independent evidence.")
    verification = VerificationAgent().verify(case, repaired, model, final, evaluator=evaluator)
    emit("verification_agent", "done", "Verification complete.", verification=verification)
    report = {
        "schema_version": 2, "case": case.name, "seed": case.seed, "model": model,
        "strategy": "fixed_checklist", "agents": ["data_detective", "method_auditor",
            "experiment_agent", "repair_agent", "verification_agent"],
        "environment": versions("numpy", "scikit-learn", "datacourt"),
        "findings": [asdict(item) for item in findings], "experiments": experiments,
        "needs_human_review": review_items(findings),
        "verification": verification,
        "interpretation": "A score decrease measures the effect of the intervention in this "
            "case. No decrease does not rule out a structural flaw: another flaw may mask it. "
            "Suspected proxies are tested but never dropped automatically. Repairs can also "
            "remove training data. Confidence intervals cover test-set sampling only. "
            "No general causal claim is made.",
    }
    if estimator is not None:
        report.update(input_type="uploaded", upload=upload_metadata, uploaded_evaluation=uploaded_evaluation)
        report["environment"]["skops"] = versions("skops")["skops"]
        report["interpretation"] = (
            "Uploaded-model metrics use its existing fitted state. All other experiments train fresh "
            "copies of its configuration on the supplied CSVs; unset random_state values use the run "
            "seed, n_jobs uses one CPU, and pipeline caching is disabled. Scores after intervention must be compared with the refit "
            "baseline, not with the originally uploaded model. Original training provenance is unverified.")
    emit("office", "complete", "Investigation complete.", report=report)
    return report
