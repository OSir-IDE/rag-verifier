import json

import pytest

from evalgen.analysis import (
    accuracy,
    analyze,
    cluster_bootstrap,
    confusion_matrix,
    decisive_on_neutral,
    discordance,
    mcnemar_exact,
    per_class,
    render_markdown,
    wilson_interval,
)


SECRET = "SECRET CLAIM TEXT that must never appear in a report"


def _item(item_id, label, group="in_scope", stratum="entailment", kind="tokens", doc="d1", source=None):

    return {
        "id": item_id,
        "doc_id": doc,
        "gruppo": group,
        "strato": stratum,
        "tipo_ancora": kind,
        "etichetta": label,
        "parafrasi_di": source,
        "claim": SECRET,
        "pool": [SECRET] * 5,
    }


# ============================================================
# STATISTICS (reference values computed by hand)
# ============================================================

@pytest.mark.parametrize(
    "k, n, low, high",
    [
        (8, 10, 0.4902, 0.9433),
        (0, 10, 0.0, 0.2775),
        (10, 10, 0.7225, 1.0),
        (64, 80, 0.6995, 0.8730),
    ],
)
def test_wilson_interval(k, n, low, high):

    lo, hi = wilson_interval(k, n)

    assert lo == pytest.approx(low, abs=1e-4)
    assert hi == pytest.approx(high, abs=1e-4)


def test_wilson_interval_empty():

    assert wilson_interval(0, 0) == (None, None)


@pytest.mark.parametrize(
    "b, c, p",
    [
        (5, 0, 0.0625),            # 2 x (1/32)
        (0, 5, 0.0625),
        (7, 3, 0.34375),           # 2 x 176/1024
        (17, 5, 2 * 35_443 / 2 ** 22),     # sum of C(22, i), i = 0..5
        (0, 0, 1.0),
        (3, 3, 1.0),
    ],
)
def test_mcnemar_exact(b, c, p):

    assert mcnemar_exact(b, c) == pytest.approx(p)


# ============================================================
# PER-ARM MEASURES
# ============================================================

ITEMS = [
    _item("1", "entailment"),
    _item("2", "contradiction", stratum="contradiction"),
    _item("3", "conflict", stratum="conflict"),
    _item("4", "neutral", stratum="neutral_slot"),
    _item("5", "neutral", stratum="neutral_subject"),
]


def test_accuracy_counts_other_outcomes_as_wrong():

    predictions = {"1": "entailment", "2": "unparseable", "3": "conflict", "4": "error"}

    result = accuracy(ITEMS, predictions)   # "5" is missing

    assert (result["successes"], result["n"]) == (2, 5)
    assert result["rate"] == pytest.approx(0.4)


def test_three_label_version_merges_conflict_into_contradiction():

    predictions = {"1": "entailment", "2": "conflict", "3": "contradiction", "4": "neutral", "5": "neutral"}

    assert accuracy(ITEMS, predictions)["successes"] == 3
    assert accuracy(ITEMS, predictions, three_labels=True)["successes"] == 5


def test_confusion_matrix_and_per_class():

    predictions = {"1": "entailment", "2": "neutral", "3": "contradiction", "4": "neutral", "5": "bogus"}
    matrix = confusion_matrix(ITEMS, predictions)

    assert matrix["contradiction"]["neutral"] == 1
    assert matrix["conflict"]["contradiction"] == 1
    assert matrix["neutral"]["error"] == 1          # unknown value counts as error
    assert sum(sum(row.values()) for row in matrix.values()) == 5

    classes = per_class(matrix)
    assert classes["neutral"]["precision"] == pytest.approx(0.5)   # 1 of 2 predicted neutral
    assert classes["neutral"]["recall"] == pytest.approx(0.5)      # 1 of 2 gold neutral
    assert classes["entailment"]["precision"] == 1.0


def test_decisive_on_neutral():

    predictions = {"4": "contradiction", "5": "neutral"}

    result = decisive_on_neutral(ITEMS, predictions)

    assert (result["successes"], result["n"]) == (1, 2)


def test_discordance():

    a = {"1": "entailment", "2": "contradiction", "3": "neutral", "4": "neutral", "5": "neutral"}
    b = {"1": "entailment", "2": "neutral", "3": "conflict", "4": "entailment", "5": "neutral"}

    result = discordance(ITEMS, a, b)

    assert result["both_correct"] == 2            # 1, 5
    assert result["only_first_correct"] == 2      # 2, 4
    assert result["only_second_correct"] == 1     # 3
    assert result["both_wrong"] == 0
    assert result["mcnemar_exact_p_descriptive"] == pytest.approx(1.0)


# ============================================================
# CLUSTER BOOTSTRAP
# ============================================================

def test_cluster_bootstrap_is_deterministic_and_bounded():

    items = [_item(str(i), "entailment", doc=f"d{i % 4}") for i in range(12)]
    predictions = {
        "A": {str(i): "entailment" for i in range(12)},
        "B": {str(i): ("entailment" if i % 3 else "neutral") for i in range(12)},
    }

    first = cluster_bootstrap(items, predictions, ["A", "B"], samples=500, seed=3)
    second = cluster_bootstrap(items, predictions, ["A", "B"], samples=500, seed=3)

    assert first == second
    assert first["documents"] == 4
    assert first["accuracy_95"]["A"] == [1.0, 1.0]
    low, high = first["accuracy_95"]["B"]
    assert 0 <= low <= 8 / 12 <= high <= 1
    assert first["difference_95"]["A - B"][0] >= 0


# ============================================================
# FULL REPORT
# ============================================================

def _full_items():

    items = []

    for i in range(30):
        label = ("entailment", "contradiction", "neutral")[i % 3]
        items.append(_item(f"in{i}", label, kind=("tokens", "score")[i % 2], doc=f"doc{i % 5}"))

    items += [_item(f"out{i}", "neutral", group="out_of_scope", kind="percent", doc="doc0") for i in range(6)]
    items += [_item(f"par{i}", items[i]["etichetta"], group="paraphrased", doc=items[i]["doc_id"],
                    source=items[i]["id"]) for i in range(5)]

    return items


def _predictions(items):

    return {
        "A1": {item["id"]: item["etichetta"] for item in items},
        "A2": {item["id"]: ("unparseable" if i % 4 == 0 else item["etichetta"]) for i, item in enumerate(items)},
    }


AUTHORS = {f"doc{i}": ("allenai" if i < 2 else "mistralai") for i in range(5)}


def test_analyze_separates_populations_and_reports_by_group():

    items = _full_items()
    report = analyze(items, _predictions(items), AUTHORS, bootstrap_samples=200)

    in_scope = report["populations"]["in_scope"]

    assert report["arms"] == ["A1", "A2"]
    assert in_scope["n"] == 30
    assert report["populations"]["out_of_scope"]["n"] == 6
    assert in_scope["arms"]["A1"]["accuracy"]["rate"] == 1.0
    assert in_scope["arms"]["A2"]["other_outcomes"]["unparseable"] == 8
    assert set(in_scope["arms"]["A1"]["by_author"]) == {"allenai", "mistralai"}
    assert set(in_scope["arms"]["A1"]["by_anchor_kind"]) == {"tokens", "score"}
    assert in_scope["pairs"]["A1 vs A2"]["only_first_correct"] == 8
    assert in_scope["references"]["always_neutral"]["successes"] == 10


def test_few_paraphrases_are_qualitative_only():

    items = _full_items()
    report = analyze(items, _predictions(items), AUTHORS, bootstrap_samples=50)

    paraphrased = report["populations"]["paraphrased"]

    assert paraphrased == {
        "n": 5,
        "qualitative_only": True,
        "reason": "fewer than 20 accepted paraphrases (amendment 3, point 6)",
    }


def test_enough_paraphrases_are_compared_with_their_originals():

    items = _full_items()
    items += [_item(f"par{i}", items[i]["etichetta"], group="paraphrased", doc=items[i]["doc_id"],
                    source=items[i]["id"]) for i in range(5, 25)]

    report = analyze(items, _predictions(items), AUTHORS, bootstrap_samples=50)
    comparison = report["populations"]["paraphrased"]["paraphrase_vs_original"]

    assert report["populations"]["paraphrased"]["n"] == 25
    assert comparison["A1"]["both_correct"] == 25


def test_report_never_contains_item_text():

    items = _full_items()
    report = analyze(items, _predictions(items), AUTHORS, bootstrap_samples=50)

    assert SECRET not in json.dumps(report)
    assert SECRET not in render_markdown(report)


def test_markdown_is_descriptive():

    items = _full_items()
    text = render_markdown(analyze(items, _predictions(items), AUTHORS, bootstrap_samples=50))

    assert "Descriptive analysis" in text
    assert "amendment 3" in text
    for word in ("better", "worse", "outperform", "significant", "migliore"):
        assert word not in text.lower()
    assert "| A1 | 100.0%" in text
