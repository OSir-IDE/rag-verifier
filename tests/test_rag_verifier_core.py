import pytest

from rag_verifier.parsing import (
    extract_anchor,
    mask_anchor,
    comparable_values,
)

from rag_verifier.symbolic import (
    symbolic_verdict,
)


CASES = [


    # ========================================================
    # KiB entailment
    # ========================================================

    pytest.param(
        (
            "The checkpoint-index memory overhead "
            "was exactly 72 KiB per shard."
        ),
        (
            "Checkpoint-index metadata consumed "
            "exactly 72 KiB per shard."
        ),
        True,
        "entailment",
        id="kib-entailment",
    ),


    # ========================================================
    # KiB contradiction
    # ========================================================

    pytest.param(
        (
            "The checkpoint-index memory overhead "
            "was exactly 72 KiB per shard."
        ),
        (
            "Checkpoint-index metadata consumed "
            "56 KiB per shard."
        ),
        True,
        "contradiction",
        id="kib-contradiction",
    ),


    # ========================================================
    # same-type wrong owner
    # ========================================================

    pytest.param(
        (
            "The checkpoint-index memory overhead "
            "was exactly 72 KiB per shard."
        ),
        (
            "Optimizer metadata consumed exactly "
            "72 KiB per shard."
        ),
        False,
        "neutral",
        id="kib-wrong-owner-neutral",
    ),


    # ========================================================
    # score contradiction
    # ========================================================

    pytest.param(
        (
            "The agent completed 7 out of 10 "
            "tool-use tasks correctly."
        ),
        (
            "The tool-use benchmark score "
            "was 5 out of 10."
        ),
        True,
        "contradiction",
        id="score-contradiction",
    ),


    # ========================================================
    # range entailment
    # ========================================================

    pytest.param(
        (
            "The recommended speculative-prefetch "
            "window was roughly 2k to 5k tokens."
        ),
        (
            "The practical speculative-prefetch window "
            "was approximately 2k to 5k tokens."
        ),
        True,
        "entailment",
        id="k-range-entailment",
    ),


    # ========================================================
    # polarity contradiction
    # ========================================================

    pytest.param(
        (
            "The fused CUDA graph-capture path "
            "was not usable in the tested runtime."
        ),
        (
            "The fused CUDA graph-capture path "
            "was usable in the tested runtime."
        ),
        True,
        "contradiction",
        id="polarity-contradiction",
    ),


    # ========================================================
    # token contradiction
    # ========================================================

    pytest.param(
        (
            "The first strong streaming "
            "backpressure point occurred "
            "at 6,144 tokens."
        ),
        (
            "The first major streaming "
            "backpressure event began "
            "at 8,192 tokens."
        ),
        True,
        "contradiction",
        id="token-contradiction",
    ),
]


# ============================================================
# SYMBOLIC VERDICT
# ============================================================

@pytest.mark.parametrize(
    "claim, evidence, relation_match, expected",
    CASES,
)
def test_symbolic_verdict(
    claim,
    evidence,
    relation_match,
    expected,
):

    result = symbolic_verdict(
        claim=claim,
        evidence=evidence,
        relation_match=relation_match,
    )

    assert result["verdict"] == expected


def test_symbolic_verdict_without_anchor_is_neutral():

    result = symbolic_verdict(
        claim="The model was trained on a large corpus.",
        evidence="The corpus contained 72 KiB of metadata.",
        relation_match=True,
    )

    assert result["verdict"] == "neutral"
    assert result["decision_stage"] == "unsupported_anchor_type"
    assert result["anchor_kind"] is None


def test_symbolic_verdict_relation_match_without_value_is_neutral():

    result = symbolic_verdict(
        claim=(
            "The checkpoint-index memory overhead "
            "was exactly 72 KiB per shard."
        ),
        evidence=(
            "The checkpoint index was stored "
            "separately from tensor payloads."
        ),
        relation_match=True,
    )

    assert result["verdict"] == "neutral"
    assert result["decision_stage"] == "relation_match_but_no_value"
    assert result["evidence_values"] == []


# ============================================================
# ANCHOR EXTRACTION
# ============================================================

@pytest.mark.parametrize(
    "text, kind, value",
    [
        ("It scored 7 out of 10.", "score", (7, 10)),
        ("It scored seven/ten.", "score", (7, 10)),
        ("The window was 2k to 5k.", "k_range", (2, 5)),
        ("It used 72 KiB per shard.", "kib", 72.0),
        ("It began at 8,192 tokens.", "token_value", 8192),
        ("The path was not usable.", "polarity", "negative"),
        ("The path was usable.", "polarity", "positive"),
    ],
)
def test_extract_anchor(
    text,
    kind,
    value,
):

    signature = extract_anchor(text)

    assert signature["kind"] == kind
    assert signature["value"] == value


def test_extract_anchor_returns_none_without_anchor():

    assert extract_anchor("The model was trained on a large corpus.") is None


def test_comparable_values_collects_all_values_of_kind():

    values = comparable_values(
        "Runs used 56 KiB and 72 KiB per shard.",
        {"kind": "kib"},
    )

    assert values == [56.0, 72.0]


# ============================================================
# POLARITY — negated phrases (audit §6.4, bug 1)
# ============================================================

def test_negated_positive_phrase_contradicts_positive_claim():

    result = symbolic_verdict(
        claim="The fused kernel was working in the tested runtime.",
        evidence="The fused kernel was not working in the tested runtime.",
        relation_match=True,
    )

    assert result["evidence_values"] == ["negative"]
    assert result["verdict"] == "contradiction"


def test_positive_phrase_inside_negative_phrase_is_not_counted():

    values = comparable_values(
        "The fused kernel was not working.",
        {"kind": "polarity"},
    )

    assert values == ["negative"]


def test_polarity_phrase_inside_a_word_is_not_an_anchor():

    assert extract_anchor("The networking stack was rebuilt.") is None


def test_polarity_phrase_inside_a_word_is_not_a_value():

    values = comparable_values(
        "The networking stack failed.",
        {"kind": "polarity"},
    )

    assert values == ["negative"]


@pytest.mark.parametrize(
    "claim, expected",
    [
        (
            "The networking path succeeded.",
            "The networking path <ANCHOR>.",
        ),
        (
            "The networking stack was working.",
            "The networking stack was <ANCHOR>.",
        ),
    ],
)
def test_polarity_masking_respects_word_boundaries(
    claim,
    expected,
):

    assert mask_anchor(claim, extract_anchor(claim)) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The path was not fully available.",
        "The run never succeeded.",
        "The kernel wasn't working.",
    ],
)
def test_negated_positive_phrase_has_no_polarity_value(text):

    assert comparable_values(text, {"kind": "polarity"}) == []


def test_negated_positive_phrase_is_not_a_claim_anchor():

    assert extract_anchor("The path was not fully available.") is None


@pytest.mark.parametrize(
    "claim",
    [
        "The path was fully available.",
        "The path was not available.",
    ],
)
def test_negated_positive_evidence_is_neutral(claim):

    result = symbolic_verdict(
        claim=claim,
        evidence="The path was not fully available.",
        relation_match=True,
    )

    assert result["verdict"] == "neutral"
    assert result["decision_stage"] == "relation_match_but_no_value"


def test_positive_phrase_without_negator_is_still_positive():

    assert comparable_values(
        "The retry succeeded.",
        {"kind": "polarity"},
    ) == ["positive"]


def test_independent_positive_phrase_is_still_counted():

    values = comparable_values(
        "The CPU path failed but the GPU path was working.",
        {"kind": "polarity"},
    )

    assert values == ["negative", "positive"]


# ============================================================
# MULTIPLE VALUES IN EVIDENCE (audit §6.4, bug 2)
# ============================================================

def test_target_among_several_distinct_values_is_ambiguous():

    result = symbolic_verdict(
        claim="The agent completed 7 out of 10 tool-use tasks.",
        evidence=(
            "The agent scored 5 out of 10 on tool-use tasks "
            "and 7 out of 10 on browsing tasks."
        ),
        relation_match=True,
    )

    assert result["verdict"] == "neutral"
    assert result["decision_stage"] == "ambiguous_multiple_values"


def test_no_matching_value_among_several_is_still_contradiction():

    result = symbolic_verdict(
        claim="The agent completed 7 out of 10 tool-use tasks.",
        evidence=(
            "The agent scored 5 out of 10 on tool-use tasks "
            "and 6 out of 10 on browsing tasks."
        ),
        relation_match=True,
    )

    assert result["verdict"] == "contradiction"
    assert result["decision_stage"] == "symbolic_mismatch"


def test_repeated_identical_value_is_not_ambiguous():

    result = symbolic_verdict(
        claim="The overhead was exactly 72 KiB per shard.",
        evidence=(
            "The overhead was 72 KiB per shard, "
            "and 72 KiB again after the restart."
        ),
        relation_match=True,
    )

    assert result["verdict"] == "entailment"


# ============================================================
# DATES READ AS SCORES (audit §6.4, bug 5)
# ============================================================

def test_out_of_score_wins_over_bare_slash_in_claim():

    signature = extract_anchor("The run on 3/4 scored 7 out of 10.")

    assert signature["value"] == (7, 10)
    assert signature["surface"] == "7 out of 10"


def test_three_part_slash_date_is_not_a_score_in_claim():

    signature = extract_anchor("The run on 3/4/2025 scored 7/10.")

    assert signature["value"] == (7, 10)


def test_three_part_slash_date_is_not_a_score_value():

    values = comparable_values(
        "On 3/4/2025 the agent scored 7/10.",
        {"kind": "score"},
    )

    assert values == [(7, 10)]


def test_date_in_evidence_does_not_make_score_ambiguous():

    result = symbolic_verdict(
        claim="The agent scored 7 out of 10.",
        evidence="On 3/4/2025 the agent scored 7 out of 10.",
        relation_match=True,
    )

    assert result["verdict"] == "entailment"


# ============================================================
# TOKEN COUNTS WITH A MAGNITUDE SUFFIX (v0.2.1)
# ============================================================

@pytest.mark.parametrize(
    "text, value",
    [
        ("The model supports 128K tokens.", 128_000),
        ("Pretraining used 50B tokens.", 50_000_000_000),
        ("The mix has 3.9T tokens.", 3_900_000_000_000),
        ("It has a 1M token context.", 1_000_000),
        ("It supports 128K token context length.", 128_000),
        ("It was trained with 8k tokens per batch.", 8_000),
        ("It has a 32k-token context window.", 32_000),
        ("The window is 1.5K tokens.", 1_500),
    ],
)
def test_extract_anchor_token_count_with_suffix(text, value):

    signature = extract_anchor(text)

    assert signature["kind"] == "token_value"
    assert signature["value"] == value


def test_comparable_values_token_count_with_suffix():

    values = comparable_values(
        "Stage one used 50B tokens; the context grew to 128K tokens.",
        {"kind": "token_value"},
    )

    assert values == [50_000_000_000, 128_000]


@pytest.mark.parametrize(
    "evidence, verdict",
    [
        ("Pretraining used 50B tokens.", "entailment"),
        ("Pretraining used 100B tokens.", "contradiction"),
        ("Pretraining used 50,000,000,000 tokens.", "entailment"),
    ],
)
def test_symbolic_verdict_token_count_with_suffix(evidence, verdict):

    result = symbolic_verdict(
        claim="Pretraining used 50B tokens.",
        evidence=evidence,
        relation_match=True,
    )

    assert result["verdict"] == verdict


@pytest.mark.parametrize(
    "claim, expected",
    [
        ("It supports 128K token context length.", "It supports <ANCHOR> context length."),
        ("Pretraining used 3.9T tokens.", "Pretraining used <ANCHOR>."),
    ],
)
def test_mask_anchor_token_count_with_suffix(claim, expected):

    assert mask_anchor(claim, extract_anchor(claim)) == expected


def test_plain_token_counts_are_unchanged():

    assert extract_anchor("It began at 8,192 tokens.")["value"] == 8192
    assert comparable_values("It used 8192 tokens.", {"kind": "token_value"}) == [8192]


# ============================================================
# MASKING
# ============================================================

def test_mask_anchor_replaces_surface():

    claim = (
        "The checkpoint-index memory overhead "
        "was exactly 72 KiB per shard."
    )

    masked = mask_anchor(
        claim,
        extract_anchor(claim),
    )

    assert masked == (
        "The checkpoint-index memory overhead "
        "was exactly <ANCHOR> per shard."
    )


@pytest.mark.parametrize(
    "claim, expected",
    [
        (
            "The agent completed 7 out  of 10 tasks.",
            "The agent completed <ANCHOR> tasks.",
        ),
        (
            "The agent completed 7 out\nof 10 tasks.",
            "The agent completed <ANCHOR> tasks.",
        ),
    ],
)
def test_mask_anchor_tolerates_irregular_whitespace(
    claim,
    expected,
):

    assert mask_anchor(claim, extract_anchor(claim)) == expected


def test_mask_anchor_raises_when_surface_is_absent():

    with pytest.raises(ValueError):
        mask_anchor(
            "The agent completed some tasks.",
            {"kind": "score", "surface": "7 out of 10", "value": (7, 10)},
        )
