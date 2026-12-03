"""Loopback-only GUI with streamed events from the actual Python workflow."""

import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from importlib.metadata import version

from datacourt.agents import MODELS
from datacourt.cases import SCENARIOS, make_case
from datacourt.workflow import investigate
from datacourt.uploads import MAX_UPLOAD_BYTES, prepare_upload


class OfficeServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port=8765):
        self.run_lock = threading.Lock()
        super().__init__(("127.0.0.1", port), OfficeHandler)


class OfficeHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _allowed_request(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return (self.headers.get("Host") in hosts and
                (origin is None or origin in {f"http://{host}" for host in hosts}))

    def _headers(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def _json(self, status, value):
        body = json.dumps(value, allow_nan=False).encode("utf-8")
        self._headers(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def do_GET(self):
        if not self._allowed_request():
            self._json(403, {"error": "Open this app using its localhost address."})
            return
        if self.path == "/api/health":
            self._json(200, {"status": "ok", "engine": "DataCourt Python", "mode": "deterministic",
                             "sklearn_version": version("scikit-learn")})
            return
        assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                  "/style.css": ("style.css", "text/css")}
        if self.path not in assets:
            self._json(404, {"error": "Not found"})
            return
        name, mime = assets[self.path]
        body = files("datacourt").joinpath("web", name).read_bytes()
        self._headers(200, f"{mime}; charset=utf-8", len(body))
        self.wfile.write(body)

    def do_POST(self):
        if not self._allowed_request():
            self._json(403, {"error": "Requests must come from this local app."})
            return
        if self.path not in ("/api/run", "/api/upload-run"):
            self._json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            upload = self.path == "/api/upload-run"
            if length < 1 or length > (MAX_UPLOAD_BYTES if upload else 2048) or self.headers.get("Content-Type") != "application/json":
                raise ValueError("Upload is too large or is not a JSON configuration.")
            config = json.loads(self.rfile.read(length))
            if not isinstance(config, dict) or (not upload and set(config) - {"scenario", "model", "seed"}):
                raise ValueError("Invalid run configuration.")
            scenario, model, seed = config.get("scenario", "combined"), config.get("model", "tree"), config.get("seed", 42)
            if not upload and (scenario not in SCENARIOS or model not in MODELS):
                raise ValueError("Choose one of the supported scenarios and models.")
            if type(seed) is not int or not 0 <= seed <= 4294967295:
                raise ValueError("Seed must be a whole number from 0 to 4294967295.")
        except (ValueError, TypeError, UnicodeDecodeError) as error:
            self._json(400, {"error": str(error)})
            return
        if not self.server.run_lock.acquire(blocking=False):
            self._json(409, {"error": "An investigation is already running. Try again when it finishes."})
            return
        try:
            self._headers(200, "application/x-ndjson; charset=utf-8")

            def publish(event):
                self.wfile.write((json.dumps(event, allow_nan=False) + "\n").encode("utf-8"))
                self.wfile.flush()

            try:
                if upload:
                    publish({"sequence": 0, "agent": "office", "state": "loading",
                             "message": "Inspecting your model file and validating the two CSV splits.", "data": {}})
                    try:
                        case, estimator, metadata = prepare_upload(config)
                    except ValueError as error:
                        publish({"agent": "office", "state": "error", "message": str(error), "data": {}})
                        return
                    investigate(case, metadata["model_type"], on_event=publish, estimator=estimator,
                                upload_metadata=metadata, retrain=config.get("retrain", False))
                else:
                    investigate(make_case(scenario, seed), model, on_event=publish)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except ValueError as error:
                publish({"agent": "office", "state": "error", "message": str(error), "data": {}})
            except Exception:
                traceback.print_exc()
                publish({"agent": "office", "state": "error", "message": "The investigation could not finish. Check the terminal and try again.", "data": {}})
                self.log_error("Investigation failed")
        finally:
            self.server.run_lock.release()
            self.close_connection = True


def serve(port=8765, open_browser=True):
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    with OfficeServer(port) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"DataCourt Agent Office: {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nDataCourt office closed.", flush=True)
