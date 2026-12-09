import base64
import csv
import io
import json
from urllib.request import Request, urlopen

import numpy as np
import pytest
import skops.io as sio
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from datacourt.cases import make_case
from datacourt.uploads import load_model, prepare_upload, read_csv
from datacourt.workflow import investigate
from test_gui import office


def csv_text(case, split):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow([*case.features, "target"])
    writer.writerows(np.column_stack((getattr(case, f"x_{split}"), getattr(case, f"y_{split}"))))
    return stream.getvalue()


def payload(estimator=None):
    case = make_case("combined")
    if estimator is None:
        estimator = DecisionTreeClassifier(random_state=42)
    estimator.fit(case.x_train, case.y_train)
    return {"model_name": "my_model.skops", "model_base64": base64.b64encode(sio.dumps(estimator)).decode(),
            "train_csv": csv_text(case, "train"), "test_csv": csv_text(case, "test"),
            "target": "target", "unavailable_features": ["post_outcome_result"], "seed": 42}


@pytest.mark.parametrize("estimator", [DecisionTreeClassifier(random_state=42),
    LogisticRegression(max_iter=1000), RandomForestClassifier(n_estimators=10, random_state=42),
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))])
def test_supported_uploads_are_evaluated_without_modifying_model(estimator):
    config = payload(estimator)
    case, model, metadata = prepare_upload(config)
    before = model.predict(case.x_test).copy()
    report = investigate(case, metadata["model_type"], estimator=model,
                         upload_metadata=metadata, retrain=False)
    assert report["verification"]["status"] == "evaluation_only"
    assert len(report["experiments"]) == 1
    assert len(report["findings"]) == 2
    assert report["experiments"][0]["name"] == "uploaded"
    np.testing.assert_array_equal(model.predict(case.x_test), before)


def test_refits_are_separate_from_original_fitted_state():
    config = payload()
    case, model, metadata = prepare_upload(config)
    model.fit(case.x_train, 1 - case.y_train)
    original_predictions = model.predict(case.x_test).copy()
    report = investigate(case, "uploaded_tree", estimator=model, upload_metadata=metadata)
    assert report["uploaded_evaluation"]["metrics"]["accuracy"] == 0
    assert report["experiments"][0]["metrics"]["accuracy"] == 1
    assert report["verification"]["status"] == "passed"
    assert report["experiments"][-1]["metrics"]["feature_count"] == 10
    np.testing.assert_array_equal(model.predict(case.x_test), original_predictions)


def test_refit_does_not_use_an_uploaded_pipeline_cache_path(tmp_path):
    config = payload(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))
    case, model, metadata = prepare_upload(config)
    cache = tmp_path / "must-not-create"
    model.set_params(memory=str(cache))
    report = investigate(case, "uploaded_pipeline", estimator=model, upload_metadata=metadata)
    assert report["verification"]["status"] == "passed"
    assert model.memory == str(cache)
    assert not cache.exists()


@pytest.mark.parametrize("text", ["", "x,target\n1\n", "x,x,target\n1,2,0\n", "x,target\na,0\n", "x,label\n1,0\n"])
def test_csv_validation(text):
    with pytest.raises(ValueError):
        read_csv(text, "target")


@pytest.mark.parametrize("edit", [
    {"model_name": "model.pkl"}, {"model_base64": "invalid!"}, {"target": "absent"},
    {"test_csv": "different,target\n1,0\n2,1\n"},
    {"train_csv": "x,target\nnan,0\n2,1\n"}, {"unavailable_features": ["missing"]},
    {"retrain": "yes"}, {"seed": -1},
])
def test_invalid_upload_rejected(edit):
    config = payload()
    config.update(edit)
    with pytest.raises(ValueError):
        prepare_upload(config)


class UnknownObject:
    pass


def test_unknown_types_never_reach_deserialization(monkeypatch):
    blob = base64.b64encode(sio.dumps(UnknownObject())).decode()
    def forbidden(*args, **kwargs):
        pytest.fail("Untrusted data must be rejected before constructing objects")
    monkeypatch.setattr(sio, "loads", forbidden)
    with pytest.raises(ValueError, match="unknown types"):
        load_model(blob, "unknown.skops")


def test_fitted_schema_mismatch_is_rejected():
    config = payload()
    config["train_csv"] = "x,target\n1,0\n2,1\n"
    config["test_csv"] = "x,target\n3,0\n4,1\n"
    config["unavailable_features"] = []
    with pytest.raises(ValueError, match="feature count"):
        prepare_upload(config)


def test_upload_route_streams_errors_and_actual_model_evaluation(office):
    base = office[1]
    config = payload()
    for invalid in (False, True):
        if invalid:
            config["model_name"] = "no.pkl"
        request = Request(base + "/api/upload-run", data=json.dumps(config).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=20) as response:
            events = [json.loads(line) for line in response]
        assert events[0]["state"] == "loading"
        assert events[-1]["state"] == ("error" if invalid else "complete")
        if not invalid:
            assert events[-1]["data"]["report"]["verification"]["status"] == "evaluation_only"
