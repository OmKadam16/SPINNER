"""Vercel serverless entry point for SPINNER's scoring API.

Open and free to everyone. Automated / agentic traffic is rate limited to
RATE_LIMIT requests per hour per client IP; exceeding it returns HTTP 429 with
a Retry-After header. Requests that carry a valid developer API key (lab members
and smartdrugdiscovery.org partners) bypass the limit entirely.

Developer keys live in the SPINNER_API_KEYS environment variable, comma
separated, and in any extra variable whose name starts with SPINNER_API_KEYS_
(e.g. SPINNER_API_KEYS_SDD_TARGETS for one partner, so that partner can be added
or revoked without retyping the shared list). Each entry is one of:

    key
    key:label
    key:label:YYYY-MM-DD      <- optional expiry date (enforced)

The label is for your own records (e.g. who holds the key). If a key has an
expiry date and today is past it, the key is rejected with HTTP 401 ("key
expired") — the holder falls back to the open, rate-limited tier by dropping the
header, or requests a renewed key. A malformed date is ignored (the key keeps
working) so a typo can never lock everyone out.

Configuration (Vercel environment variables, all optional):
  SPINNER_API_KEYS          Developer keys (see format above).
  SPINNER_API_KEYS_<NAME>   More developer keys, same format, one variable per
                            partner (optional).
  SPINNER_RATE_LIMIT        Requests/hour for anonymous callers (default 100).
  UPSTASH_REDIS_REST_URL    Upstash Redis REST URL — enables rate limiting.
  UPSTASH_REDIS_REST_TOKEN  Upstash Redis REST token.

If the Upstash variables are not set, rate limiting is disabled (the service
stays open), so the app works before the store is provisioned. Any store error
fails OPEN.
"""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
import json
import os
import sys

# The scoring code lives in the repo's src/ package; make it importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Rate limiting and key checks are shared with api/expand.py; the underscore names
# are kept because tests/test_api_keys.py exercises them through this module.
from spinner.access import authorize  # noqa: E402
from spinner.access import key_registry as _key_registry  # noqa: E402,F401
from spinner.access import key_status as _key_status  # noqa: E402,F401
from spinner.webapp import analyze_edges_text  # noqa: E402


class handler(BaseHTTPRequestHandler):
    server_version = "SpinnerVercel/0.3"

    def log_message(self, format, *args):  # noqa: A002
        return

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")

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

    def do_POST(self):
        headers, rejection = authorize(self.headers)
        if rejection:
            status, payload, extra = rejection
            self._send_json(status, payload, extra)
            return
        size = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            result = analyze_edges_text(
                str(payload.get("text", "")),
                iterations=int(payload.get("iterations", 80)),
                include_novel=bool(payload.get("includeNovel", False)),
                device=str(payload.get("device", "cpu")),
                seeds=payload.get("seeds"),
            )
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, headers)
            return
        self._send_json(HTTPStatus.OK, result, headers)
