import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from datacourt.cases import make_case
from datacourt.gui import OfficeServer
from datacourt.workflow import investigate


@pytest.fixture
def office():
    server = OfficeServer(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def post(base, config, **headers):
    return urlopen(Request(base + "/api/run", data=json.dumps(config).encode(),
                           headers={"Content-Type": "application/json", **headers}), timeout=20)


def test_workflow_observer_streams_actual_evidence():
    events = []
    report = investigate(make_case(), on_event=events.append)
    assert events[-1]["state"] == "complete"
    assert events[-1]["data"]["report"] == report
    assert [e["sequence"] for e in events] == list(range(1, len(events) + 1))
    assert events[0]["agent"] == "data_detective"
    assert events[0]["state"] == "working"
    assert events[1]["data"]["findings"][0]["evidence"]["training_rows"] == 120
    results = [e["data"]["experiment"] for e in events if "experiment" in e["data"]]
    assert results == report["experiments"]
    assert events[-2]["data"]["verification"] == report["verification"]


def test_gui_serves_assets_and_real_report(office):
    server, base = office
    for path, expected in (("/", b"Agent Office"), ("/app.js", b"/api/run"),
                           ("/style.css", b"prefers-reduced-motion")):
        with urlopen(base + path, timeout=5) as response:
            assert response.status == 200
            assert expected in response.read()
    with post(base, {"scenario": "combined", "model": "tree", "seed": 42}) as response:
        assert response.headers["Content-Type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in response]
    report = events[-1]["data"]["report"]
    assert report["verification"]["status"] == "passed"
    assert len(report["findings"]) == 2
    assert report["experiments"][0]["metrics"]["accuracy"] == 1
    assert report["experiments"][-1]["metrics"]["accuracy"] < 1
    assert not server.run_lock.locked()


@pytest.mark.parametrize("config", [[], {"scenario": "unknown"}, {"model": "other"},
    {"seed": True}, {"seed": -1}, {"seed": 1.5}, {"seed": 4294967296}, {"run_code": "x"}])
def test_gui_rejects_invalid_runs(office, config):
    with pytest.raises(HTTPError) as error:
        post(office[1], config)
    assert error.value.code == 400


def test_gui_rejects_cross_origin_and_arbitrary_paths(office):
    base = office[1]
    with pytest.raises(HTTPError) as error:
        post(base, {}, Origin="https://example.com")
    assert error.value.code == 403
    with pytest.raises(HTTPError) as error:
        urlopen(base + "/../pyproject.toml", timeout=5)
    assert error.value.code == 404


def test_gui_reports_busy_engine(office):
    server, base = office
    server.run_lock.acquire()
    try:
        with pytest.raises(HTTPError) as error:
            post(base, {})
        assert error.value.code == 409
    finally:
        server.run_lock.release()
