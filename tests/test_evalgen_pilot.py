import json
from collections import Counter

import pytest

from evalgen.documents import load_documents
from evalgen.pilot import (
    candidate_counts,
    decide,
    measure_yield,
    project,
    warnings,
)


def _yield(any_=24, strata=(24, 24, 20, 20, 24), out_of_scope=12):

    """
    Same shape as measure_yield: sentences with any constructible
    stratum, and sentences allowing each stratum.
    """

    names = ("entailment", "contradiction", "neutral_subject", "neutral_slot", "conflict")
    counter = Counter({("in_scope", s): n for s, n in zip(names, strata)})
    counter[("in_scope", "any")] = any_
    counter[("out_of_scope", "any")] = out_of_scope

    return counter


# ============================================================
# PROJECTION AND RULE
# ============================================================

@pytest.mark.parametrize(
    "holdout_documents, reserve, capacity, n_projected, n",
    [
        (40, 3, 12, 480, 300),   # ceil(100 / 40) = 3
        (20, 5, 10, 200, 150),
        (10, 10, 5, 50, None),
    ],
)
def test_projection_and_decision(holdout_documents, reserve, capacity, n_projected, n):

    projection = project({"a": _yield(), "b": _yield()}, holdout_documents)

    assert projection["reserve_per_document"] == reserve
    assert projection["in_scope_capacity_per_document"] == capacity
    assert projection["n_projected"] == n_projected
    assert decide(projection["n_projected"])[0] == n


def test_projection_averages_uneven_documents():

    # (min(4, 10) + min(24, 10)) / 2 = 7 per document, x 20 = 140.
    projection = project({"a": _yield(any_=4, strata=(4, 4, 4, 4, 0)), "b": _yield()}, 20)

    assert projection["usable_in_scope_per_pilot_document"] == 7
    assert projection["n_projected"] == 140


@pytest.mark.parametrize(
    "n_projected, extension_used, n, text",
    [
        (300, False, 300, "n = 300"),
        (299.9, False, 150, "n = 150"),
        (150, False, 150, "n = 150"),
        (149.9, False, None, "extend the document list once"),
        (149.9, True, None, "not feasible"),
    ],
)
def test_decide_boundaries(n_projected, extension_used, n, text):

    decided_n, decision = decide(n_projected, extension_used)

    assert decided_n == n
    assert decision.startswith(text)


def test_warnings_flag_missing_stratum_and_out_of_scope():

    projection = project(
        {"a": _yield(strata=(24, 24, 0, 20, 24), out_of_scope=1)},
        40,
    )
    n, _ = decide(projection["n_projected"])
    found = warnings(projection, n)

    assert n == 300
    assert any(w.startswith("stratum neutral_subject") for w in found)
    assert any(w.startswith("out of scope") for w in found)


def test_no_warnings_when_balanced():

    projection = project({"a": _yield(), "b": _yield()}, 40)

    assert warnings(projection, 300) == []


# ============================================================
# ON THE SYNTHETIC DEVELOPMENT DOCUMENTS
# ============================================================

def test_candidate_counts(docs_folder):

    counts = candidate_counts(load_documents(docs_folder))

    assert counts["doc0"] == Counter({
        "in_scope/kib": 6,
        "in_scope/tokens": 6,
        "in_scope/score": 6,
        "in_scope/k_range": 6,
        "out_of_scope/data_size": 6,
        "out_of_scope/duration": 6,
        "polarity/polarity": 6,
        "not_candidate/no_quantity": 12,
    })


def test_measure_yield_is_bounded_and_deterministic(docs_folder):

    documents = load_documents(docs_folder)
    first = measure_yield(documents, seed=0)

    assert first == measure_yield(documents, seed=0)

    for counter in first.values():
        assert 0 < counter[("in_scope", "any")] <= 24
        for stratum in ("entailment", "contradiction", "neutral_subject", "neutral_slot", "conflict"):
            assert counter[("in_scope", stratum)] <= counter[("in_scope", "any")]


def test_every_constructible_stratum_is_measured(docs_folder):

    yields = measure_yield(load_documents(docs_folder), seed=0)
    projection = project(yields, 40)

    # The synthetic documents allow all five strata.
    assert all(value > 0 for value in projection["strata_projected"].values())
    assert not [w for w in warnings(projection, 300) if w.startswith("stratum")]


def _two_organizations(docs_folder):

    """
    Rewrite documents.json so doc0, doc2, doc4 belong to "alpha"
    and doc1, doc3, doc5 to "beta" (text and hashes unchanged).
    """

    path = docs_folder / "documents.json"
    entries = json.loads(path.read_text(encoding="utf-8"))

    for number, entry in enumerate(entries):
        entry["organization"] = "alpha" if number % 2 == 0 else "beta"

    path.write_text(json.dumps(entries), encoding="utf-8")

    return docs_folder


def test_cli_excludes_organizations_from_the_calculation(docs_folder, tmp_path, capsys):

    from tools.pilot_feasibility import main

    folder = _two_organizations(docs_folder)
    report_path = tmp_path / "pilot.json"

    assert main([
        str(folder), "--holdout-documents", "40",
        "--exclude-organizations", "beta",
        "--json", str(report_path),
    ]) == 0

    output = capsys.readouterr().out
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert "documents in the calculation: 3 (excluded: 3)" in output
    for doc_id in ("doc0", "doc2", "doc4"):
        assert f"{doc_id} (alpha)" in output

    assert report["included_documents"] == ["doc0", "doc2", "doc4"]
    assert report["excluded_documents"] == ["doc1", "doc3", "doc5"]
    assert report["projection"]["n_pilot_documents"] == 3
    assert report["candidate_totals"]["in_scope/kib"] == 18


def test_cli_warns_about_unknown_organizations(docs_folder, capsys):

    from tools.pilot_feasibility import main

    folder = _two_organizations(docs_folder)

    assert main([
        str(folder), "--holdout-documents", "40",
        "--exclude-organizations", "gamma",
    ]) == 0

    output = capsys.readouterr().out

    assert "warning: organization not in documents.json: gamma" in output
    assert "documents in the calculation: 6 (excluded: 0)" in output


def test_cli_reports_exclusion_reasons_and_survives_operator_errors(docs_folder, tmp_path, capsys, monkeypatch):

    import evalgen.build as build_module
    from tools.pilot_feasibility import main

    def _raise(*args, **kwargs):
        raise RuntimeError("operator bug")

    monkeypatch.setattr(build_module, "perturb_value", _raise)
    monkeypatch.setattr(build_module, "conflicting_copy", _raise)

    report_path = tmp_path / "pilot.json"

    assert main([str(docs_folder), "--holdout-documents", "40", "--json", str(report_path)]) == 0

    output = capsys.readouterr().out
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert "exclusion reasons" in output
    assert "operator_not_applicable" in output
    assert "operator errors: {'RuntimeError':" in output
    assert report["exclusion_reasons"]["operator_not_applicable"] > 0
    assert report["operator_errors"]["RuntimeError"] > 0


def test_cli_reports_decision_and_writes_json(docs_folder, tmp_path, capsys):

    from tools.pilot_feasibility import main

    report_path = tmp_path / "pilot.json"

    assert main([str(docs_folder), "--holdout-documents", "40", "--json", str(report_path)]) == 0

    output = capsys.readouterr().out
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert "DECISION (preregistered rule): n = " in output
    assert report["decision"]["n"] in (150, 300)
    assert report["projection"]["n_holdout_documents"] == 40
    assert report["candidate_totals"]["in_scope/kib"] == 36
    # Aggregates only: no sentence text on stdout.
    assert "KiB per shard" not in output
