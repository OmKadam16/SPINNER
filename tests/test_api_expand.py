"""api/expand.py: the Vercel function, exercised over a real local socket."""

import importlib.util
import json
import os
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

HERE = os.path.dirname(__file__)
EXPAND = os.path.join(HERE, "..", "api", "expand.py")


@pytest.fixture
def base_url(monkeypatch):
    for name in list(os.environ):
        if name.startswith("SPINNER_API_KEYS") or name in {"UPSTASH_REDIS_REST_URL", "KV_REST_API_URL"}:
            monkeypatch.delenv(name)
    monkeypatch.delenv("SPINNER_PPI_PREDICTOR_URL", raising=False)
    spec = importlib.util.spec_from_file_location("spinner_api_expand", EXPAND)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _request(url, body=None, method=None):
    data = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_get_reports_capabilities(base_url):
    status, body = _request(base_url)
    assert status == 200
    assert body["aiAvailable"] is False and body["maxSeeds"] == 50 and body["maxAddNodes"] == 100


def test_empty_request_is_a_json_400(base_url):
    status, body = _request(base_url, {"proteins": ""})
    assert status == 400 and "at least one" in body["error"]


def test_bad_json_is_a_json_400(base_url):
    status, body = _request(base_url, b"{not json", method="POST")
    assert status == 400 and "error" in body


def test_too_many_seeds_is_rejected_before_any_lookup(base_url):
    status, body = _request(base_url, {"proteins": [f"G{i}" for i in range(51)]})
    assert status == 400 and "At most 50" in body["error"]


def test_ai_without_predictor_is_a_400(base_url):
    status, body = _request(base_url, {"proteins": "TP53", "includeAi": True})
    assert status == 400 and "SPINNER_PPI_PREDICTOR_URL" in body["error"]


def test_oversized_body_is_a_413(base_url):
    status, body = _request(base_url, {"proteins": "A" * 40_000})
    assert status == 413


def test_invalid_content_length_is_a_json_400(base_url):
    import http.client

    host, port = base_url.removeprefix("http://").split(":")
    for value in ("abc", "-5"):
        conn = http.client.HTTPConnection(host, int(port), timeout=5)
        conn.putrequest("POST", "/")
        conn.putheader("Content-Length", value)
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 400
        assert json.loads(resp.read()) == {"error": "Invalid Content-Length."}
        conn.close()


@pytest.mark.parametrize("body", [
    {"proteins": 123},
    {"proteins": ["TP53", 5]},
    {"proteins": {"a": 1}},
    {"proteins": "TP53", "addNodes": True},
])
def test_wrong_types_are_a_json_400_not_a_dropped_connection(base_url, body):
    status, payload = _request(base_url, body)
    assert status == 400 and "error" in payload
