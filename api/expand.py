"""Vercel serverless entry point for SPINNER's protein expansion API.

``POST /api/expand`` turns a few seed proteins into a weighted interaction
network (STRING, plus optional AI-predicted interactions) that can be sent
straight to ``/api/analyze``. ``GET /api/expand`` reports which options this
deployment supports. The same rate limiting and developer API keys as
``api/analyze.py`` apply to POST requests.

Configuration (Vercel environment variables, all optional):
  SPINNER_PPI_PREDICTOR_URL  Base URL of the AI interaction predictor. When it is
                             not set, AI predictions are unavailable and the
                             rest of the endpoint works as usual.
"""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
import json
import os
import sys

# The expansion code lives in the repo's src/ package; make it importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from spinner.access import authorize  # noqa: E402
from spinner.expand import (  # noqa: E402
    MAX_BODY_BYTES,
    ExpandError,
    UpstreamError,
    capabilities,
    expand_request,
    parse_content_length,
)


class handler(BaseHTTPRequestHandler):
    server_version = "SpinnerVercel/0.3"

    def log_message(self, format, *args):  # noqa: A002
        return

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._cors()
        for name, value in (extra_headers or {}).items():
            self.send_header(name, str(value))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(int(HTTPStatus.NO_CONTENT))
        self._cors()
        self.end_headers()

    def do_GET(self):
        self._send_json(HTTPStatus.OK, capabilities())

    def do_POST(self):
        headers, rejection = authorize(self.headers)
        if rejection:
            status, payload, extra = rejection
            self._send_json(status, payload, extra)
            return
        try:
            size = parse_content_length(self.headers.get("Content-Length"))
        except ExpandError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, headers)
            return
        if size > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request body is too large."}, headers)
            return
        try:
            result = expand_request(json.loads(self.rfile.read(size).decode("utf-8")))
        except UpstreamError as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)}, headers)
        except (ExpandError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, headers)
        else:
            self._send_json(HTTPStatus.OK, result, headers)
