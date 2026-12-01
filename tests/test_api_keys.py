"""Developer-key registry in api/analyze.py (no scoring engines needed)."""

import datetime
import importlib.util
import os
import sys
import types

import pytest

HERE = os.path.dirname(__file__)
ANALYZE = os.path.join(HERE, "..", "api", "analyze.py")


@pytest.fixture
def analyze(monkeypatch):
    # api/analyze.py imports the scoring entry point at load time; stub it so the
    # key logic can be tested without numpy/scipy or the engine packages.
    stub = types.ModuleType("spinner.webapp")
    stub.analyze_edges_text = lambda *a, **k: {}
    monkeypatch.setitem(sys.modules, "spinner.webapp", stub)
    for name in list(os.environ):
        if name.startswith("SPINNER_API_KEYS"):
            monkeypatch.delenv(name)
    spec = importlib.util.spec_from_file_location("spinner_api_analyze", ANALYZE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shared_list_still_works(analyze, monkeypatch):
    monkeypatch.setenv("SPINNER_API_KEYS", "spnr_a:owner, spnr_b:lab:2027-05-27")
    reg = analyze._key_registry()
    assert reg == {"spnr_a": None, "spnr_b": datetime.date(2027, 5, 27)}


def test_partner_variable_is_read_beside_the_list(analyze, monkeypatch):
    monkeypatch.setenv("SPINNER_API_KEYS", "spnr_a:owner")
    monkeypatch.setenv("SPINNER_API_KEYS_SDD_TARGETS", "spnr_c:sdd-targets:2027-06-01")
    reg = analyze._key_registry()
    assert reg == {"spnr_a": None, "spnr_c": datetime.date(2027, 6, 1)}
    assert analyze._key_status({"X-API-Key": "spnr_c"})[0] == "valid"
    assert analyze._key_status({"Authorization": "Bearer spnr_a"})[0] == "valid"


def test_partner_variable_works_without_the_list(analyze, monkeypatch):
    monkeypatch.setenv("SPINNER_API_KEYS_SDD_TARGETS", "spnr_c:sdd-targets")
    assert analyze._key_status({"X-API-Key": "spnr_c"})[0] == "valid"
    assert analyze._key_status({"X-API-Key": "spnr_x"})[0] == "absent"


def test_partner_key_expiry_is_enforced(analyze, monkeypatch):
    monkeypatch.setenv("SPINNER_API_KEYS_OLD", "spnr_d:old-partner:2020-01-01")
    assert analyze._key_status({"X-API-Key": "spnr_d"})[0] == "expired"


def test_similar_names_are_ignored(analyze, monkeypatch):
    monkeypatch.setenv("SPINNER_API_KEYSX", "spnr_e:not-a-key-variable")
    assert analyze._key_status({"X-API-Key": "spnr_e"})[0] == "absent"
