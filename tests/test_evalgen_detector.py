import pytest

from evalgen.detector import (
    detect,
    sentence_candidate,
)


def _kinds(text):

    return [(q.kind, q.value) for q in detect(text)]


# ============================================================
# IN-SCOPE KINDS
# ============================================================

@pytest.mark.parametrize(
    "text, expected",
    [
        ("The agent scored 7/10 on the suite.", [("score", (7, 10))]),
        ("It solved 7 out of 10 tasks.", [("score", (7, 10))]),
        ("It solved 7 of 10 tasks.", [("score", (7, 10))]),
        ("It solved seven out of twelve tasks.", [("score", (7, 12))]),
        ("The window was 2k to 5k.", [("k_range", (2, 5))]),
        ("The window was 2K–5K.", [("k_range", (2, 5))]),
        ("The window was 2-5k.", [("k_range", (2, 5))]),
        ("The window was 1.5k-4k.", [("k_range", (1.5, 4))]),
        ("It used 72 KiB per shard.", [("kib", 72)]),
        ("It used 1,024 KiB per shard.", [("kib", 1024)]),
        ("It used 0.5 KiB per shard.", [("kib", 0.5)]),
        ("Context grew to 8,192 tokens.", [("tokens", 8192)]),
        ("Context grew to 8192 tokens.", [("tokens", 8192)]),
        ("Context grew to 8K tokens.", [("tokens", 8000)]),
        ("A 32k-token context window.", [("tokens", 32000)]),
        ("It handles 1M context tokens.", [("tokens", 1_000_000)]),
    ],
)
def test_in_scope_kinds(text, expected):

    assert _kinds(text) == expected
    assert all(q.in_scope for q in detect(text))


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Pretraining used 50B tokens.", [("tokens", 50_000_000_000)]),
        ("The mix has 3.9T tokens.", [("tokens", 3_900_000_000_000)]),
        ("**Training data:** 5T tokens<br>", [("tokens", 5_000_000_000_000)]),
        ("Stage two added 100b tokens.", [("tokens", 100_000_000_000)]),
    ],
)
def test_billion_and_trillion_token_suffixes(text, expected):

    assert _kinds(text) == expected


@pytest.mark.parametrize(
    "text, numbers, magnitude",
    [
        ("under 1GB of RAM", ["1"], None),
        ("Latency was 35ms.", ["35"], None),
        ("The mix has 3.9T tokens.", ["3.9"], "T"),
        ("It handles 8,192 tokens.", ["8,192"], None),
        ("It solved seven out of twelve tasks.", ["seven", "twelve"], None),
        ("The window was 2K–5K.", ["2", "5"], None),
    ],
)
def test_quantity_carries_number_spans_and_magnitude(text, numbers, magnitude):

    (quantity,) = detect(text)

    assert [quantity.surface[start:end] for start, end in quantity.numbers] == numbers
    assert quantity.magnitude == magnitude


def test_surface_and_span_point_into_the_text():

    text = "Context grew to 8,192 tokens today."
    (quantity,) = detect(text)

    assert quantity.surface == "8,192 tokens"
    assert text[quantity.start:quantity.end] == quantity.surface


# ============================================================
# OUT-OF-SCOPE KINDS
# ============================================================

@pytest.mark.parametrize(
    "text, expected",
    [
        ("Released on 2025-03-04.", [("date", "2025-03-04")]),
        ("Released on 3/4/2025.", [("date", "3/4/2025")]),
        ("Released on March 4, 2025.", [("date", "March 4, 2025")]),
        ("Released in March 2025.", [("date", "March 2025")]),
        ("Throughput was 1,200 tokens/s.", [("rate", 1200)]),
        ("Throughput was 40 tokens per second.", [("rate", 40)]),
        ("The file is 72 KB.", [("data_size", 72)]),
        ("The model needs 16 GB.", [("data_size", 16)]),
        ("Accuracy rose by 4.5%.", [("percent", 4.5)]),
        ("Latency dropped to 35 ms.", [("duration", 35)]),
        ("Startup takes 3 s.", [("duration", 3)]),
    ],
)
def test_out_of_scope_kinds(text, expected):

    assert _kinds(text) == expected
    assert not any(q.in_scope for q in detect(text))


# ============================================================
# BOUNDARIES AND OVERLAPS
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "The aspect ratio is 16/9.",       # x > y is not a score
        "Support starts in the 2020s.",    # not a duration
        "Version 2.1/3 was skipped.",      # decimal before the slash
        "The networking stack was rebuilt.",
    ],
)
def test_no_quantity(text):

    assert detect(text) == []


def test_three_part_date_is_not_a_score():

    assert _kinds("On 3/4/2025 the agent scored 7/10.") == [
        ("date", "3/4/2025"),
        ("score", (7, 10)),
    ]


def test_k_range_wins_over_tokens():

    assert _kinds("A window of 2k to 5k tokens.") == [("k_range", (2, 5))]


def test_rate_wins_over_tokens():

    assert _kinds("Peak 900 tokens/sec with 8,192 tokens of context.") == [
        ("rate", 900),
        ("tokens", 8192),
    ]


# ============================================================
# POLARITY
# ============================================================

@pytest.mark.parametrize(
    "text, expected",
    [
        ("The fused path was usable.", [("polarity", "positive")]),
        ("The fused path was not usable.", [("polarity", "negative")]),
        ("The fused path was not working.", [("polarity", "negative")]),
        ("The fused path was not fully available.", []),
        ("The retry never succeeded.", []),
    ],
)
def test_polarity(text, expected):

    assert _kinds(text) == expected


# ============================================================
# SENTENCE CANDIDATES
# ============================================================

@pytest.mark.parametrize(
    "sentence, group, kind, reason",
    [
        ("The agent scored 7/10.", "in_scope", "score", "one_in_scope_quantity"),
        ("Released on 2025-03-04, it scored 7/10.", "in_scope", "score", "one_in_scope_quantity"),
        ("It scored 7/10 with 8,192 tokens.", None, None, "multiple_in_scope_quantities"),
        ("Latency dropped to 35 ms.", "out_of_scope", "duration", "one_out_of_scope_quantity"),
        ("It took 35 ms and 2 GB.", None, None, "multiple_out_of_scope_quantities"),
        ("The fused path was usable.", "polarity", "polarity", "one_polarity_phrase"),
        ("Docs were updated.", None, None, "no_quantity"),
    ],
)
def test_sentence_candidate(sentence, group, kind, reason):

    candidate = sentence_candidate(sentence)

    assert candidate.group == group
    assert candidate.reason == reason
    assert (candidate.quantity.kind if candidate.quantity else None) == kind
