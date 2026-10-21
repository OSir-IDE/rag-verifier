import string
import subprocess
import sys

import pytest

from evalgen.direct_prompt import (
    DIRECT_PROMPT,
    UNPARSEABLE,
    build_prompt,
    extract_label,
)


EVIDENCE = [
    "The cache index used 72 KiB per shard.",
    "The optimizer state used 56 KiB per shard.",
    "The router buffer was rewritten for clarity.",
]


# ============================================================
# PROMPT
# ============================================================

def test_prompt_has_exactly_the_expected_placeholders():

    fields = {name for _, name, _, _ in string.Formatter().parse(DIRECT_PROMPT) if name}

    assert fields == {"claim", "evidence_1", "evidence_2", "evidence_3"}


def test_build_prompt_keeps_ranker_order():

    prompt = build_prompt("The cache index used 72 KiB per shard.", EVIDENCE)

    assert "Claim: The cache index used 72 KiB per shard.\n" in prompt
    assert (
        f"[1] {EVIDENCE[0]}\n"
        f"[2] {EVIDENCE[1]}\n"
        f"[3] {EVIDENCE[2]}\n"
    ) in prompt
    assert prompt.endswith("LABEL: <entailment|contradiction|conflict|neutral>")


def test_build_prompt_uses_the_first_three_ranked_sentences():

    prompt = build_prompt("claim", EVIDENCE + ["a fourth sentence", "a fifth sentence"])

    assert "a fourth sentence" not in prompt
    assert f"[3] {EVIDENCE[2]}" in prompt


def test_build_prompt_needs_three_sentences():

    with pytest.raises(ValueError, match="needs 3"):
        build_prompt("claim", EVIDENCE[:2])


def test_braces_in_the_text_are_kept_literally():

    prompt = build_prompt("Set {batch_size} to 8,192 tokens.", ["{a}", "b", "c"])

    assert "Claim: Set {batch_size} to 8,192 tokens." in prompt
    assert "[1] {a}" in prompt


def test_module_loads_no_model():

    completed = subprocess.run(
        [sys.executable, "-c", "import sys, evalgen.direct_prompt; print('torch' in sys.modules)"],
        capture_output=True, text=True, check=True,
    )

    assert completed.stdout.strip() == "False"


# ============================================================
# LABEL EXTRACTION
# ============================================================

@pytest.mark.parametrize(
    "output, label",
    [
        # Well formed.
        ("LABEL: entailment", "entailment"),
        ("LABEL: contradiction", "contradiction"),
        ("LABEL: conflict", "conflict"),
        ("LABEL: neutral", "neutral"),
        ("LABEL:neutral", "neutral"),
        ("LABEL: neutral.", "neutral"),
        # Case.
        ("label: Contradiction", "contradiction"),
        ("Label: CONFLICT", "conflict"),
        # Extra text around.
        ("Let me compare the values.\nLABEL: contradiction\nThe evidence says 56 KiB.", "contradiction"),
        ("Answer -> LABEL: entailment (value matches)", "entailment"),
        # Two labels: the first one counts.
        ("LABEL: neutral\nLABEL: entailment", "neutral"),
        ("LABEL: conflict, or maybe LABEL: contradiction", "conflict"),
        # An echoed format line is not a label; the first valid one counts.
        ("LABEL: <entailment|contradiction|conflict|neutral>\nLABEL: neutral", "neutral"),
    ],
)
def test_extract_label(output, label):

    assert extract_label(output) == label


@pytest.mark.parametrize(
    "output",
    [
        "",
        None,
        "The answer is entailment.",           # no "LABEL:"
        "LABEL: maybe",                         # not one of the four
        "LABEL: neutrality",                    # not a whole word
        "LABEL entailment",                     # no colon
        "LABEL: <entailment|contradiction|conflict|neutral>",
    ],
)
def test_unparseable_outputs(output):

    assert extract_label(output) == UNPARSEABLE
