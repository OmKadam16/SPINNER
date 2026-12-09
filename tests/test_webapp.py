from __future__ import annotations

from spinner.webapp import analyze_edges_text, read_interactions_text


def test_read_interactions_text_accepts_headered_tsv():
    frame = read_interactions_text("node1\tnode2\tweight\nA\tB\t0.7\nB\tC\t0.8\n")
    assert list(frame.columns) == ["node_a", "node_b", "weight"]
    assert frame["weight"].tolist() == [0.7, 0.8]


def test_analyze_edges_text_returns_spinner_payload():
    payload = analyze_edges_text(
        "node1\tnode2\tweight\nA\tB\t0.9\nB\tC\t0.9\nA\tC\t0.5\n",
        iterations=3,
        include_novel=False,
        device="cpu",
    )
    assert payload["summary"]["nodeCount"] == 3
    assert len(payload["edges"]) == 3
    assert {"rawWeight", "wiper1", "wiper2"}.issubset(payload["edges"][0])


def test_seeds_change_winner_seed_or_expand(monkeypatch):
    from spinner import webapp

    seen = []
    real = webapp.run_winner

    def spy(genes, *args, **kwargs):
        seen.append(dict(zip(genes["gene"], genes["seed_or_expand"])))
        return real(genes, *args, **kwargs)

    monkeypatch.setattr(webapp, "run_winner", spy)
    text = "node1\tnode2\tweight\nA\tB\t0.9\nB\tC\t0.8\nA\tC\t0.5\n"

    plain = analyze_edges_text(text, iterations=3)
    seeded = analyze_edges_text(text, iterations=3, seeds=["A", "NOPE"])

    assert seen[0] == {"A": "S", "B": "S", "C": "S"}  # today's behaviour
    assert seen[1] == {"A": "S", "B": "E", "C": "E"}  # unknown seeds are ignored
    assert all("isSeed" not in node for node in plain["nodes"])
    assert {n["id"]: n["isSeed"] for n in seeded["nodes"]} == {"A": True, "B": False, "C": False}


def test_unusable_seeds_leave_output_unchanged():
    text = "node1\tnode2\tweight\nA\tB\t0.9\nB\tC\t0.8\nA\tC\t0.5\n"
    plain = analyze_edges_text(text, iterations=3)
    assert analyze_edges_text(text, iterations=3, seeds=["NOPE"]) == plain
    assert analyze_edges_text(text, iterations=3, seeds=[]) == plain
    assert analyze_edges_text(text, iterations=3, seeds=None) == plain


def test_seeds_accept_a_string_and_ignore_junk(monkeypatch):
    from spinner import webapp

    seen = []
    real = webapp.run_winner

    def spy(genes, *args, **kwargs):
        seen.append(dict(zip(genes["gene"], genes["seed_or_expand"])))
        return real(genes, *args, **kwargs)

    monkeypatch.setattr(webapp, "run_winner", spy)
    text = "node1\tnode2\tweight\nA\tB\t0.9\nB\tC\t0.8\nA\tC\t0.5\n"

    analyze_edges_text(text, iterations=3, seeds="A, NOPE")
    analyze_edges_text(text, iterations=3, seeds=["B", 7, None])

    assert seen[0] == {"A": "S", "B": "E", "C": "E"}  # a string is split, not iterated per character
    assert seen[1] == {"A": "E", "B": "S", "C": "E"}  # non-string items are ignored
