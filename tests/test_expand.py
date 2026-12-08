"""Seed expansion (spinner.expand) against recorded STRING / UniProt responses.

Fixtures in tests/fixtures were recorded for TP53, KRAS and EGFR; no test touches
the network. The AI predictor is a small fake that follows the documented contract.
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import pytest

from spinner import expand as ex

FIXTURES = Path(__file__).parent / "fixtures"


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


class FakeWeb:
    """Stands in for ex._http and records every call."""

    def __init__(self, predictor=None, uniprot_error=None):
        self.calls: list[tuple[str, dict | None, object]] = []
        self.predictor = predictor
        self.uniprot_error = uniprot_error

    def __call__(self, url, params=None, *, body=None, timeout=0):
        self.calls.append((url, params, body))
        if url.endswith("/get_string_ids"):
            ids = params["identifiers"]
            name = "string_get_string_ids_neighbours.json" if "ENSP" in ids else "string_get_string_ids.json"
            return _fixture(name)
        if url.endswith("/network"):
            return _fixture("string_network.json")
        if url.startswith(ex.UNIPROT_SEARCH):
            if self.uniprot_error:
                raise RuntimeError(self.uniprot_error)
            return _fixture("uniprot_search.tsv")
        if url.endswith("/predict"):
            return json.dumps(self.predictor(body))
        raise AssertionError(f"unexpected request {url}")

    def calls_to(self, suffix):
        return [c for c in self.calls if c[0].endswith(suffix)]


@pytest.fixture
def web(monkeypatch):
    monkeypatch.delenv(ex.PREDICTOR_ENV, raising=False)
    fake = FakeWeb()
    monkeypatch.setattr(ex, "_http", fake)
    return fake


def fake_predictor(pairs, unresolved=()):
    def predict(body):
        return {"model": "fake@1", "pairs": pairs, "unresolved": list(unresolved), "elapsedMs": 5}

    return predict


def test_parse_symbols_accepts_mixed_separators_and_dedupes():
    assert ex.parse_symbols("TP53, KRAS\nEGFR;tp53  BRCA1") == ["TP53", "KRAS", "EGFR", "BRCA1"]
    assert ex.parse_symbols(["TP53 KRAS", "egfr"]) == ["TP53", "KRAS", "egfr"]


def test_expand_marks_seeds_and_known_edges(web):
    result = ex.expand("TP53, KRAS, EGFR, NOTAGENE123", add_nodes=5)
    assert result["seeds"] == ["TP53", "KRAS", "EGFR"]
    assert result["unresolved"] == ["NOTAGENE123"]
    nodes = {n["id"]: n for n in result["nodes"]}
    assert {i for i, n in nodes.items() if n["seed"]} == {"TP53", "KRAS", "EGFR"}
    assert nodes["TP53"]["uniprot"] == "P04637"
    assert nodes["TP53"]["name"] == "Cellular tumor antigen p53"
    assert nodes["TP53"]["annotation"].startswith("Cellular tumor antigen p53")
    assert nodes["RIN1"]["seed"] is False and nodes["RIN1"]["uniprot"] == "Q13671"
    edges = {(e["a"], e["b"]): e for e in result["edges"]}
    kras_tp53 = edges[("KRAS", "TP53")]
    assert kras_tp53["source"] == "string"
    assert kras_tp53["weight"] == kras_tp53["stringScore"] == pytest.approx(0.954)
    assert kras_tp53["aiScore"] is None
    assert all(e["a"] < e["b"] for e in result["edges"])
    assert any("NOTAGENE123" in w for w in result["summary"]["warnings"])
    # The text is a valid edge list for /api/analyze.
    assert result["text"].splitlines()[0] == "node1\tnode2\tweight"
    assert len(result["text"].splitlines()) == len(result["edges"]) + 1


def test_expand_uses_documented_string_parameters(web):
    ex.expand("TP53 KRAS EGFR", add_nodes=7, min_score=0.9, species=9606)
    (_, resolve, _), = web.calls_to("get_string_ids")[:1]
    assert resolve["identifiers"] == "TP53\rKRAS\rEGFR"
    assert resolve["echo_query"] == 1 and resolve["caller_identity"] == "SPINNER"
    (_, network, _), = web.calls_to("/network")
    assert network["add_nodes"] == 7 and network["required_score"] == 900 and network["species"] == 9606
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(
        next(c[0] for c in web.calls if c[0].startswith(ex.UNIPROT_SEARCH))).query)["query"][0]
    assert "gene_exact:TP53" in query and "organism_id:9606" in query


def test_ai_layer_merges_known_and_predicted_edges(web, monkeypatch):
    monkeypatch.setenv(ex.PREDICTOR_ENV, "https://predictor.example/")
    web.predictor = fake_predictor([
        {"a": "KRAS", "b": "TP53", "score": 0.91},   # known edge, confirmed
        {"a": "EGFR", "b": "KRAS", "score": 0.30},   # known edge, weak AI score
        {"a": "EGFR", "b": "TP53", "score": 0.20},   # below the threshold
        {"a": "PTK6", "b": "RIN1", "score": 0.93},   # not known, above the 0.9 cutoff -> predicted only
        {"a": "GHOST", "b": "TP53", "score": 0.99},  # not in the network -> ignored
    ])
    result = ex.expand("TP53 KRAS EGFR", add_nodes=5, include_ai=True)
    edges = {(e["a"], e["b"]): e for e in result["edges"]}
    assert edges[("KRAS", "TP53")]["source"] == "both"
    assert edges[("KRAS", "TP53")]["aiScore"] == pytest.approx(0.91)
    assert edges[("KRAS", "TP53")]["weight"] == pytest.approx(0.954)  # STRING score kept
    assert edges[("EGFR", "KRAS")]["source"] == "string"
    assert edges[("EGFR", "KRAS")]["aiScore"] == pytest.approx(0.30)
    predicted = edges[("PTK6", "RIN1")]
    assert predicted["source"] == "predicted" and predicted["stringScore"] is None
    assert predicted["weight"] == predicted["aiScore"] == pytest.approx(0.93)
    assert ("GHOST", "TP53") not in edges
    assert result["ai"]["used"] and result["ai"]["model"] == "fake@1"
    assert result["summary"]["predictedEdgeCount"] == 1
    # The request follows the contract.
    (url, _, body), = web.calls_to("/predict")
    assert url == "https://predictor.example/predict"
    assert body["species"] == 9606 and body["pairs"] is None
    assert body["proteins"][:3] == ["TP53", "KRAS", "EGFR"] and len(body["proteins"]) <= 50


def test_ai_requested_without_predictor_is_a_clear_error(web):
    with pytest.raises(ex.ExpandError, match="SPINNER_PPI_PREDICTOR_URL"):
        ex.expand("TP53", include_ai=True)


def test_predictor_failure_keeps_known_edges_and_warns(web, monkeypatch):
    monkeypatch.setenv(ex.PREDICTOR_ENV, "https://predictor.example")
    web.predictor = lambda body: {"pairs": "nope"}
    result = ex.expand("TP53 KRAS EGFR", include_ai=True)
    assert result["ai"]["used"] is False and "error" in result["ai"]
    assert all(e["source"] == "string" for e in result["edges"])
    assert any("AI predictor" in w for w in result["summary"]["warnings"])


def test_predictor_scores_outside_unit_interval_are_rejected(web, monkeypatch):
    monkeypatch.setenv(ex.PREDICTOR_ENV, "https://predictor.example")
    web.predictor = fake_predictor([{"a": "KRAS", "b": "TP53", "score": 1.7}])
    result = ex.expand("TP53 KRAS EGFR", include_ai=True)
    assert result["ai"]["used"] is False


def test_predictor_protein_list_is_capped(web, monkeypatch):
    monkeypatch.setenv(ex.PREDICTOR_ENV, "https://predictor.example")
    web.predictor = fake_predictor([])
    monkeypatch.setattr(ex, "MAX_PREDICTOR_PROTEINS", 4)
    result = ex.expand("TP53 KRAS EGFR", add_nodes=5, include_ai=True)
    (_, _, body), = web.calls_to("/predict")
    assert len(body["proteins"]) == 4 and body["proteins"][:3] == ["TP53", "KRAS", "EGFR"]
    assert any("AI predictions cover 4 of" in w for w in result["summary"]["warnings"])


def test_input_caps_and_validation(web):
    with pytest.raises(ex.ExpandError, match="at least one"):
        ex.expand("  ,  ")
    with pytest.raises(ex.ExpandError, match="At most 50"):
        ex.expand([f"G{i}" for i in range(51)])
    with pytest.raises(ex.ExpandError, match="addNodes"):
        ex.expand("TP53", add_nodes=101)
    with pytest.raises(ex.ExpandError, match="minScore"):
        ex.expand("TP53", min_score=1.5)
    with pytest.raises(ex.ExpandError, match="whole number"):
        ex.expand("TP53", add_nodes="many")
    assert not web.calls  # nothing was fetched for rejected input


def test_unresolvable_seeds_and_empty_networks_are_errors(web, monkeypatch):
    monkeypatch.setattr(ex, "_http", lambda url, *a, **k: "[]")
    with pytest.raises(ex.ExpandError, match="None of the proteins"):
        ex.expand("FOO1")
    web2 = FakeWeb()
    monkeypatch.setattr(ex, "_http", lambda url, params=None, **k: (
        "[]" if url.endswith("/network") else web2(url, params, **k)))
    with pytest.raises(ex.ExpandError, match="No interactions"):
        ex.expand("TP53 KRAS EGFR")


def test_string_failure_is_an_upstream_error(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("could not reach string-db.org: timed out")

    monkeypatch.setattr(ex, "_http", boom)
    with pytest.raises(ex.UpstreamError, match="STRING request failed"):
        ex.expand("TP53")


def test_uniprot_failure_degrades_with_a_warning(monkeypatch):
    monkeypatch.delenv(ex.PREDICTOR_ENV, raising=False)
    monkeypatch.setattr(ex, "_http", FakeWeb(uniprot_error="HTTP 503"))
    result = ex.expand("TP53 KRAS EGFR", add_nodes=5)
    assert all(n["uniprot"] is None for n in result["nodes"])
    assert any("UniProt lookup failed" in w for w in result["summary"]["warnings"])


def test_expand_request_maps_json_fields(web):
    result = ex.expand_request({"proteins": "TP53 KRAS EGFR", "addNodes": 5, "minScore": 0.7})
    assert result["summary"]["addNodes"] == 5
    with pytest.raises(ex.ExpandError, match="JSON object"):
        ex.expand_request(["TP53"])


def test_capabilities_reflect_predictor_setting(monkeypatch):
    monkeypatch.delenv(ex.PREDICTOR_ENV, raising=False)
    assert ex.capabilities()["aiAvailable"] is False
    monkeypatch.setenv(ex.PREDICTOR_ENV, "https://predictor.example")
    assert ex.capabilities()["aiAvailable"] is True


def test_synonym_matches_are_reported_in_a_warning(web, monkeypatch):
    rows = json.loads(_fixture("string_get_string_ids.json"))
    rows[0]["queryItem"] = "P53ALIAS"  # STRING matched a different spelling to this protein
    original = web.__call__

    def patched(url, params=None, **k):
        if url.endswith("/get_string_ids") and "ENSP" not in params["identifiers"]:
            return json.dumps(rows)
        return original(url, params, **k)

    monkeypatch.setattr(ex, "_http", patched)
    result = ex.expand("P53ALIAS KRAS EGFR")
    assert any("P53ALIAS ->" in w for w in result["summary"]["warnings"])
