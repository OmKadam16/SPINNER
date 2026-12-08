"""Build a SPINNER edge list from a handful of seed proteins.

Seeds are resolved and expanded with the public STRING API
(https://string-db.org/help/api/); UniProt supplies accessions and protein
names. An optional AI layer scores protein pairs through an external predictor
service (see ``predict_pairs`` for the request/response contract). Everything
here uses only the standard library, so it also runs inside the lightweight
Vercel function ``api/expand.py``.

No fallback data is ever invented: when an upstream service fails the caller
gets an :class:`UpstreamError`, or — for the optional layers (UniProt, AI) — a
warning that says what is missing.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterable, Sequence

STRING_API = "https://string-db.org/api/json"
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"
USER_AGENT = "SPINNER (aimed-lab/SPINNER)"
CALLER_IDENTITY = "SPINNER"
PREDICTOR_ENV = "SPINNER_PPI_PREDICTOR_URL"

DEFAULT_SPECIES = 9606
MAX_SEEDS = 50
MAX_ADD_NODES = 100
# The predictor contract accepts up to 50 proteins, but all-pairs cost grows as
# n^2 (~0.2 s per pair on a 2-vCPU CPU host). 15 proteins = 105 pairs, which a
# cold predictor finishes inside the 60 s function budget.
MAX_PREDICTOR_PROTEINS = 15
DEFAULT_ADD_NODES = 10
DEFAULT_MIN_SCORE = 0.7
# 0.9, not lower: the 35M PLM-interact model over-scores well-studied hub proteins
# (e.g. INS-TP53 0.96), so a strict cutoff keeps AI-only edges to the confident tail.
DEFAULT_AI_THRESHOLD = 0.9

STRING_TIMEOUT = 25
UNIPROT_TIMEOUT = 15
PREDICTOR_TIMEOUT = 50

_SYMBOL_SPLIT = re.compile(r"[\s,;]+")
_GENE_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")


class ExpandError(ValueError):
    """The request cannot be served (bad input, nothing found). HTTP 400."""


class UpstreamError(RuntimeError):
    """A required upstream service (STRING) failed. HTTP 502."""


def parse_content_length(value: str | None) -> int:
    """Return a Content-Length header as a non-negative int, else raise ExpandError."""
    try:
        size = int(value if value is not None else "0")
    except ValueError:
        size = -1
    if size < 0:
        raise ExpandError("Invalid Content-Length.")
    return size


def parse_symbols(value: str | Iterable[str]) -> list[str]:
    """Split protein symbols on commas, semicolons, spaces and new lines.

    Duplicates are dropped case-insensitively; the first spelling is kept.
    """
    parts = _SYMBOL_SPLIT.split(value) if isinstance(value, str) else [
        piece for item in value for piece in _SYMBOL_SPLIT.split(str(item))
    ]
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        part = part.strip()
        if part and part.upper() not in seen:
            seen.add(part.upper())
            out.append(part)
    return out


def predictor_url() -> str:
    """Base URL of the AI predictor service, or "" when it is not configured."""
    return os.environ.get(PREDICTOR_ENV, "").strip().rstrip("/")


def ai_available() -> bool:
    return bool(predictor_url())


def _http(url: str, params: dict[str, Any] | None = None, *, body: Any = None,
          timeout: float = STRING_TIMEOUT) -> str:
    """One HTTP round trip. ``params`` -> form POST, ``body`` -> JSON POST, else GET.

    Kept as a single seam so tests can replace it and never touch the network.
    """
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif params is not None:
        data = urllib.parse.urlencode(params).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200].strip()
        raise RuntimeError(f"HTTP {exc.code} from {urllib.parse.urlsplit(url).netloc}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"could not reach {urllib.parse.urlsplit(url).netloc}: {reason}") from exc


def _string_json(endpoint: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    params = {**params, "caller_identity": CALLER_IDENTITY}
    try:
        payload = json.loads(_http(f"{STRING_API}/{endpoint}", params))
    except (RuntimeError, ValueError) as exc:
        raise UpstreamError(f"STRING request failed: {exc}") from exc
    if isinstance(payload, dict):
        raise UpstreamError(f"STRING error: {payload.get('error') or payload.get('Error') or payload}")
    if not isinstance(payload, list):
        raise UpstreamError("STRING returned an unexpected response")
    return payload


def resolve_symbols(symbols: Sequence[str], species: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Map symbols to STRING proteins. Returns (resolved records, unresolved symbols)."""
    rows = _string_json(
        "get_string_ids",
        {"identifiers": "\r".join(symbols), "species": species, "echo_query": 1, "limit": 1},
    )
    by_query = {str(row.get("queryItem", "")).upper(): row for row in rows}
    resolved: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for symbol in symbols:
        row = by_query.get(symbol.upper())
        if row is None:
            unresolved.append(symbol)
        else:
            resolved.append(row)
    return resolved, unresolved


def fetch_network(string_ids: Sequence[str], species: int, add_nodes: int,
                  min_score: float) -> list[dict[str, Any]]:
    return _string_json(
        "network",
        {
            "identifiers": "\r".join(string_ids),
            "species": species,
            "add_nodes": add_nodes,
            "required_score": int(round(min_score * 1000)),
        },
    )


def fetch_annotations(string_ids: Sequence[str], species: int) -> dict[str, str]:
    """STRING one-line description per stringId (used for the non-seed nodes)."""
    if not string_ids:
        return {}
    rows = _string_json(
        "get_string_ids",
        {"identifiers": "\r".join(string_ids), "species": species, "echo_query": 1, "limit": 1},
    )
    return {str(r.get("stringId")): str(r.get("annotation") or "") for r in rows}


def fetch_uniprot(genes: Sequence[str], species: int) -> dict[str, dict[str, str]]:
    """Reviewed UniProt accession and protein name per gene symbol (best effort)."""
    genes = [g for g in genes if _GENE_SAFE.match(g)]
    if not genes:
        return {}
    clause = " OR ".join(f"gene_exact:{g}" for g in genes)
    params = {
        "query": f"({clause}) AND organism_id:{species} AND reviewed:true",
        "fields": "accession,gene_primary,protein_name",
        "format": "tsv",
        "size": min(500, max(25, len(genes) * 2)),
    }
    text = _http(f"{UNIPROT_SEARCH}?{urllib.parse.urlencode(params)}", timeout=UNIPROT_TIMEOUT)
    found: dict[str, dict[str, str]] = {}
    for line in text.splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) < 3 or not fields[1]:
            continue
        accession, gene, protein = fields[0], fields[1].split()[0], fields[2]
        # "Cellular tumor antigen p53 (Antigen NY-CO-13) ..." -> recommended name only.
        name = protein.split(" (", 1)[0].strip()
        found.setdefault(gene.upper(), {"uniprot": accession, "proteinName": name})
    return found


def predict_pairs(proteins: Sequence[str], species: int, url: str) -> dict[str, Any]:
    """Call the AI predictor.

    ``POST {url}/predict`` with ``{"proteins": [...], "species": 9606, "pairs": null}``
    answers ``{"model": "name@version", "pairs": [{"a": "A", "b": "B", "score": 0.93}],
    "unresolved": [...], "elapsedMs": 1234}`` with scores in [0, 1]. Anything else is
    reported as an :class:`UpstreamError`.
    """
    try:
        payload = json.loads(
            _http(f"{url}/predict", body={"proteins": list(proteins), "species": species, "pairs": None},
                  timeout=PREDICTOR_TIMEOUT)
        )
    except (RuntimeError, ValueError) as exc:
        raise UpstreamError(f"AI predictor request failed: {exc}") from exc
    pairs = payload.get("pairs") if isinstance(payload, dict) else None
    if not isinstance(pairs, list):
        raise UpstreamError("AI predictor returned a response without a pairs list")
    clean = []
    for pair in pairs:
        try:
            a, b, score = str(pair["a"]), str(pair["b"]), float(pair["score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise UpstreamError("AI predictor returned a malformed pair") from exc
        if not 0.0 <= score <= 1.0:
            raise UpstreamError(f"AI predictor returned a score outside [0, 1]: {score}")
        clean.append({"a": a, "b": b, "score": score})
    return {
        "model": str(payload.get("model", "unknown")),
        "pairs": clean,
        "unresolved": [str(x) for x in payload.get("unresolved") or []],
        "elapsedMs": payload.get("elapsedMs"),
    }


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _as_int(value: Any, name: str, low: int, high: int, default: int) -> int:
    if value is None:
        return default
    try:
        if isinstance(value, bool):
            raise TypeError("bool")
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ExpandError(f"{name} must be a whole number") from exc
    if not low <= number <= high:
        raise ExpandError(f"{name} must be between {low} and {high}")
    return number


def _as_score(value: Any, name: str, default: float) -> float:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ExpandError(f"{name} must be a number between 0 and 1") from exc
    if not 0.0 <= number <= 1.0:
        raise ExpandError(f"{name} must be a number between 0 and 1")
    return number


def expand(
    proteins: str | Iterable[str],
    *,
    species: Any = None,
    add_nodes: Any = None,
    min_score: Any = None,
    include_ai: bool = False,
    ai_threshold: Any = None,
) -> dict[str, Any]:
    """Expand seed proteins into a weighted interaction network.

    Returns ``nodes``, ``edges``, a ready-to-score tab-separated ``text`` edge
    list, the resolved ``seeds`` and a ``summary``. Each edge carries
    ``source`` (``"string"``, ``"predicted"`` or ``"both"``), the STRING combined
    score ``stringScore``, the AI score ``aiScore`` (or ``None``) and ``weight``:
    the STRING score for known edges and the AI score for predicted-only ones.
    """
    symbols = parse_symbols(proteins)
    if not symbols:
        raise ExpandError("Provide at least one protein symbol.")
    if len(symbols) > MAX_SEEDS:
        raise ExpandError(f"At most {MAX_SEEDS} seed proteins are allowed (got {len(symbols)}).")
    species = _as_int(species, "species", 1, 10_000_000, DEFAULT_SPECIES)
    add_nodes = _as_int(add_nodes, "addNodes", 0, MAX_ADD_NODES, DEFAULT_ADD_NODES)
    min_score = _as_score(min_score, "minScore", DEFAULT_MIN_SCORE)
    ai_threshold = _as_score(ai_threshold, "aiThreshold", DEFAULT_AI_THRESHOLD)
    url = predictor_url()
    if include_ai and not url:
        raise ExpandError(f"AI predictions are not configured on this server ({PREDICTOR_ENV} is not set).")

    warnings: list[str] = []
    resolved, unresolved = resolve_symbols(symbols, species)
    if not resolved:
        raise ExpandError(f"None of the proteins could be resolved in STRING: {', '.join(unresolved)}.")
    seed_ids = {row["stringId"]: row["preferredName"] for row in resolved}
    seed_names = [row["preferredName"] for row in resolved]
    if unresolved:
        warnings.append(f"Not found in STRING and skipped: {', '.join(unresolved)}.")
    # STRING matches synonyms and near-misses; say so when a symbol became another name.
    renamed = [f"{q} -> {row['preferredName']}" for row in resolved
               if (q := str(row.get("queryItem", ""))).upper() != str(row["preferredName"]).upper()]
    if renamed:
        warnings.append(f"STRING matched some symbols to different proteins: {', '.join(renamed)}. Check these are the ones you meant.")

    string_edges = fetch_network(list(seed_ids), species, add_nodes, min_score)
    id_to_name = dict(seed_ids)
    edges: dict[tuple[str, str], dict[str, Any]] = {}
    for row in string_edges:
        a, b = row["preferredName_A"], row["preferredName_B"]
        id_to_name[row["stringId_A"]], id_to_name[row["stringId_B"]] = a, b
        if a == b:
            continue
        score = float(row["score"])
        key = _pair_key(a, b)
        edges[key] = {
            "a": key[0], "b": key[1], "weight": score, "source": "string",
            "stringScore": score, "aiScore": None,
        }

    names = set(seed_names) | {n for pair in edges for n in pair}
    ai: dict[str, Any] = {"enabled": bool(url), "used": False}
    if include_ai:
        # The predictor is capped at MAX_PREDICTOR_PROTEINS: all seeds first, then
        # the neighbours best connected to them in STRING.
        strength: dict[str, float] = {}
        for (a, b), edge in edges.items():
            for node in (a, b):
                strength[node] = max(strength.get(node, 0.0), edge["stringScore"])
        neighbours = sorted(names - set(seed_names), key=lambda n: (-strength.get(n, 0.0), n))
        room = max(0, MAX_PREDICTOR_PROTEINS - len(seed_names))
        sent = seed_names + neighbours[:room]
        if len(neighbours) > room:
            warnings.append(
                f"AI predictions cover {len(sent)} of {len(names)} proteins "
                f"(seeds first, then the best-connected neighbours; AI scoring is capped at {MAX_PREDICTOR_PROTEINS} proteins to stay within the time limit)."
            )
        try:
            result = predict_pairs(sent, species, url)
        except UpstreamError as exc:
            ai.update(error=str(exc))
            warnings.append(f"{exc}. Showing known STRING interactions only.")
        else:
            ai.update(used=True, model=result["model"], elapsedMs=result["elapsedMs"],
                      proteinsSent=len(sent), unresolved=result["unresolved"])
            for pair in result["pairs"]:
                if pair["a"] == pair["b"] or not {pair["a"], pair["b"]} <= names:
                    continue
                key = _pair_key(pair["a"], pair["b"])
                edge = edges.get(key)
                if edge is not None:
                    edge["aiScore"] = pair["score"]
                    if pair["score"] >= ai_threshold:
                        edge["source"] = "both"
                elif pair["score"] >= ai_threshold:
                    edges[key] = {
                        "a": key[0], "b": key[1], "weight": pair["score"], "source": "predicted",
                        "stringScore": None, "aiScore": pair["score"],
                    }

    if not edges:
        raise ExpandError(
            "No interactions found for these proteins at this confidence. "
            "Lower the minimum score or add more neighbours."
        )

    annotations = {row["stringId"]: str(row.get("annotation") or "") for row in resolved}
    name_to_id = {name: sid for sid, name in id_to_name.items()}
    rest = [name_to_id[n] for n in sorted(names - set(seed_names)) if n in name_to_id]
    try:
        annotations.update(fetch_annotations(rest, species))
    except UpstreamError as exc:
        warnings.append(f"Protein descriptions unavailable: {exc}")
    try:
        uniprot = fetch_uniprot(sorted(names), species)
    except RuntimeError as exc:
        uniprot = {}
        warnings.append(f"UniProt lookup failed, so accessions and 3D structures are unavailable: {exc}")

    nodes = []
    for name in sorted(names):
        sid = name_to_id.get(name)
        info = uniprot.get(name.upper(), {})
        nodes.append({
            "id": name,
            "seed": name in seed_names,
            "stringId": sid,
            "uniprot": info.get("uniprot"),
            "name": info.get("proteinName"),
            "annotation": annotations.get(sid, "") if sid else "",
        })

    edge_list = [edges[key] for key in sorted(edges)]
    text = "node1\tnode2\tweight\n" + "\n".join(
        f"{e['a']}\t{e['b']}\t{e['weight']:.3f}" for e in edge_list
    )
    return {
        "species": species,
        "seeds": seed_names,
        "unresolved": unresolved,
        "nodes": nodes,
        "edges": edge_list,
        "text": text,
        "ai": ai,
        "summary": {
            "seedCount": len(seed_names),
            "nodeCount": len(nodes),
            "edgeCount": len(edge_list),
            "knownEdgeCount": sum(1 for e in edge_list if e["source"] != "predicted"),
            "predictedEdgeCount": sum(1 for e in edge_list if e["source"] == "predicted"),
            "addNodes": add_nodes,
            "minScore": min_score,
            "warnings": warnings,
        },
    }


MAX_BODY_BYTES = 32 * 1024


def capabilities() -> dict[str, Any]:
    """What ``GET /api/expand`` reports, so a UI can enable or disable options."""
    return {
        "aiAvailable": ai_available(),
        "maxSeeds": MAX_SEEDS,
        "maxAddNodes": MAX_ADD_NODES,
        "defaultSpecies": DEFAULT_SPECIES,
    }


def expand_request(payload: Any) -> dict[str, Any]:
    """Run :func:`expand` from a decoded ``POST /api/expand`` JSON body."""
    if not isinstance(payload, dict):
        raise ExpandError("Request body must be a JSON object.")
    proteins = payload.get("proteins", "")
    if not (isinstance(proteins, str)
            or (isinstance(proteins, list) and all(isinstance(p, str) for p in proteins))):
        raise ExpandError("proteins must be a string or a list of strings.")
    return expand(
        proteins,
        species=payload.get("species"),
        add_nodes=payload.get("addNodes"),
        min_score=payload.get("minScore"),
        include_ai=bool(payload.get("includeAi", False)),
        ai_threshold=payload.get("aiThreshold"),
    )
