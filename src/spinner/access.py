"""Rate limiting and developer-key checks shared by SPINNER's Vercel functions.

``api/analyze.py`` and ``api/expand.py`` both gate ``POST`` requests with
:func:`authorize`. Behaviour, environment variables and the key format are
documented in the docstring of ``api/analyze.py``. Standard library only.
"""

from __future__ import annotations

import datetime
import hmac
import json
import os
import time
import urllib.request
from http import HTTPStatus

WINDOW_MS = 3600 * 1000


def rate_limit() -> int:
    try:
        return max(1, int(os.environ.get("SPINNER_RATE_LIMIT", "100")))
    except ValueError:
        return 100


def key_registry() -> dict:
    """Map developer api_key -> expiry (datetime.date) or None (never expires).

    Reads SPINNER_API_KEYS plus every SPINNER_API_KEYS_<NAME> variable, in name
    order, so a partner key can live in its own variable.
    """
    names = ["SPINNER_API_KEYS"] + sorted(
        n for n in os.environ if n.startswith("SPINNER_API_KEYS_")
    )
    raw = ",".join(os.environ.get(n, "") for n in names)
    reg = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        key = fields[0].strip()
        if not key:
            continue
        expiry = None
        if len(fields) >= 3 and fields[2].strip():
            try:
                expiry = datetime.date.fromisoformat(fields[2].strip())
            except ValueError:
                expiry = None  # malformed date -> ignore (never lock out)
        reg[key] = expiry
    return reg


def request_key(headers) -> str:
    key = headers.get("X-API-Key", "").strip()
    if not key:
        auth = headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
    return key


def key_status(headers):
    """Classify the request's developer key.

    Returns (status, expiry) where status is:
      "valid"   present, recognised, not expired -> bypass the rate limit
      "expired" present, recognised, past its expiry date -> reject (401)
      "absent"  no key, or an unrecognised key -> anonymous, rate limited
    """
    key = request_key(headers)
    if not key:
        return "absent", None
    matched = None
    for known, expiry in key_registry().items():
        if hmac.compare_digest(key, known):
            matched = expiry
            break
    else:
        return "absent", None  # unknown key -> treat as anonymous
    if matched is not None and datetime.date.today() > matched:
        return "expired", matched
    return "valid", matched


def client_ip(headers) -> str:
    fwd = headers.get("X-Forwarded-For", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return headers.get("X-Real-IP", "") or "unknown"


# Sliding-window-log rate limiter run atomically inside Redis via one EVAL.
# Returns {allowed, count, reset_ms}. Trims the window, counts, and only records
# the request when it is allowed, so a rejected request is not counted.
_LUA = (
    "local k=KEYS[1] local now=tonumber(ARGV[1]) local win=tonumber(ARGV[2]) "
    "local lim=tonumber(ARGV[3]) local m=ARGV[4] "
    "redis.call('ZREMRANGEBYSCORE',k,0,now-win) "
    "local c=redis.call('ZCARD',k) "
    "if c>=lim then local o=redis.call('ZRANGE',k,0,0,'WITHSCORES') "
    "local r=win if o[2] then r=(tonumber(o[2])+win)-now end return {0,c,r} end "
    "redis.call('ZADD',k,now,m) redis.call('PEXPIRE',k,win) return {1,c+1,win}"
)


def check_rate(ip: str, limit: int):
    """Return (allowed, remaining, reset_seconds). Fails OPEN on any problem."""
    # Vercel's Upstash/KV integration injects KV_REST_API_* (the same Upstash REST
    # endpoint + token); accept either naming so it works out of the box.
    url = (os.environ.get("UPSTASH_REDIS_REST_URL") or os.environ.get("KV_REST_API_URL") or "").rstrip("/")
    token = os.environ.get("UPSTASH_REDIS_REST_TOKEN") or os.environ.get("KV_REST_API_TOKEN") or ""
    if not url or not token:
        return True, limit, 0  # rate limiting disabled
    now = int(time.time() * 1000)
    member = f"{now}-{os.urandom(4).hex()}"
    body = json.dumps(
        ["EVAL", _LUA, "1", f"rl:{ip}", str(now), str(WINDOW_MS), str(limit), member]
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            res = json.loads(resp.read().decode("utf-8")).get("result") or [1, 0, 0]
        allowed = bool(int(res[0]))
        count = int(res[1])
        reset_s = max(1, int(int(res[2]) / 1000)) if len(res) > 2 else 60
        return allowed, max(0, limit - count), reset_s
    except Exception:
        return True, limit, 0  # fail open — never break the free service


def authorize(headers):
    """Gate one POST request.

    Returns ``(response_headers, rejection)``. ``rejection`` is ``None`` when the
    request may proceed, else ``(HTTPStatus, payload, response_headers)`` ready to
    be sent as JSON.
    """
    limit = rate_limit()
    status, expiry = key_status(headers)
    if status == "valid":
        return {"X-RateLimit-Bypass": "api-key"}, None
    if status == "expired":
        return {}, (
            HTTPStatus.UNAUTHORIZED,
            {
                "error": (
                    f"Developer API key expired on {expiry.isoformat()}. Request a "
                    "renewed key (lab members / smartdrugdiscovery.org partners), or "
                    "drop the key header to use the free rate-limited tier."
                )
            },
            {"X-API-Key-Status": f"expired:{expiry.isoformat()}"},
        )
    # absent / unknown key -> anonymous, rate limited
    allowed, remaining, reset_s = check_rate(client_ip(headers), limit)
    out = {
        "X-RateLimit-Limit": limit,
        "X-RateLimit-Remaining": remaining,
        "X-RateLimit-Reset": reset_s,
    }
    if allowed:
        return out, None
    out["Retry-After"] = reset_s
    return out, (
        HTTPStatus.TOO_MANY_REQUESTS,
        {
            "error": (
                f"Rate limit exceeded ({limit} requests/hour). Retry in "
                f"{reset_s}s, or use a developer API key for unlimited "
                "access (lab members and smartdrugdiscovery.org partners)."
            )
        },
        out,
    )
