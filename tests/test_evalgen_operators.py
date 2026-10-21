import random
import re

import pytest

from evalgen.detector import detect, sentence_candidate
from evalgen.operators import (
    conflicting_copy,
    find_subject,
    perturb_polarity,
    perturb_value,
    swap_subject,
)


def _quantity(sentence):

    return sentence_candidate(sentence).quantity


# ============================================================
# VALUE OPERATORS
# ============================================================

@pytest.mark.parametrize(
    "sentence",
    [
        "The agent scored 7/10 on the suite.",
        "The agent solved 7 out of 10 tasks.",
        "The agent solved seven out of twelve tasks.",
        "The window was 2k to 5k.",
        "The window was 2K–5K.",
        "The window was 1.5k-4k.",
        "Metadata used 72 KiB per shard.",
        "Metadata used 1,024 KiB per shard.",
        "Metadata used 0.5 KiB per shard.",
        "Context grew to 8,192 tokens.",
        "Context grew to 8K tokens.",
        "It has a 32k-token context window.",
    ],
)
@pytest.mark.parametrize("seed", range(5))
def test_value_operator_changes_value_and_keeps_kind(sentence, seed):

    quantity = _quantity(sentence)
    perturbation = perturb_value(sentence, quantity, random.Random(seed))

    assert perturbation is not None
    assert perturbation.new_value != quantity.value

    new_quantity = _quantity(perturbation.text)

    assert new_quantity.kind == quantity.kind
    assert new_quantity.value == perturbation.new_value

    # Only the quantity changes; the rest of the sentence is intact.
    assert perturbation.text[:quantity.start] == sentence[:quantity.start]


@pytest.mark.parametrize(
    "sentence",
    [
        "It can run inference on one image with under 1GB of GPU RAM.",
        "Latency was 35ms on average.",
        "The cache used 512KiB per shard.",
    ],
)
def test_value_operator_handles_units_attached_to_the_number(sentence):

    quantity = _quantity(sentence)
    perturbation = perturb_value(sentence, quantity, random.Random(0))

    assert perturbation is not None
    assert _quantity(perturbation.text).kind == quantity.kind
    assert _quantity(perturbation.text).value == perturbation.new_value != quantity.value
    # The unit stays attached, as in the original.
    assert quantity.surface[-2:] == _quantity(perturbation.text).surface[-2:]


@pytest.mark.parametrize(
    "sentence, pattern",
    [
        ("Pretraining used 50B tokens.", r"\d+B tokens"),
        ("The mix has 3.9T tokens.", r"\d+\.\dT tokens"),
    ],
)
def test_value_operator_scales_billion_and_trillion_suffixes(sentence, pattern):

    quantity = _quantity(sentence)
    perturbation = perturb_value(sentence, quantity, random.Random(0))

    assert perturbation.new_value != quantity.value
    assert re.fullmatch(pattern, detect(perturbation.text)[0].surface)


@pytest.mark.parametrize(
    "sentence, expected_surface_pattern",
    [
        ("Context grew to 8,192 tokens.", r"\d{1,2},\d{3} tokens"),
        ("Context grew to 8K tokens.", r"\d+K tokens"),
        ("The agent solved seven out of twelve tasks.", r"[a-z]+ out of twelve"),
        ("The window was 1.5k-4k.", r"\d+\.\dk-\d+k"),
    ],
)
def test_value_operator_keeps_format(sentence, expected_surface_pattern):

    perturbation = perturb_value(sentence, _quantity(sentence), random.Random(0))

    assert re.fullmatch(expected_surface_pattern, detect(perturbation.text)[0].surface)


def test_score_numerator_stays_within_total():

    sentence = "The agent scored 1/1 on the probe."

    for seed in range(10):
        perturbation = perturb_value(sentence, _quantity(sentence), random.Random(seed))
        assert perturbation.new_value == (0, 1)


def test_k_range_keeps_lower_bound_below_upper():

    sentence = "The window was 1k to 2k."

    for seed in range(20):
        lo, hi = perturb_value(sentence, _quantity(sentence), random.Random(seed)).new_value
        assert 0 < lo < hi


def test_same_seed_same_perturbation():

    sentence = "Context grew to 8,192 tokens."
    quantity = _quantity(sentence)

    assert perturb_value(sentence, quantity, random.Random(42)) == perturb_value(
        sentence, quantity, random.Random(42)
    )


@pytest.mark.parametrize(
    "sentence",
    [
        "Latency dropped to 35 ms.",
        "Accuracy rose by 4.5%.",
        "The model needs 16 GB.",
        "Throughput was 1,200 tokens/s.",
    ],
)
def test_out_of_scope_numeric_quantities_are_scaled(sentence):

    quantity = _quantity(sentence)
    perturbation = perturb_value(sentence, quantity, random.Random(0))

    assert perturbation.operator == "scale_factor"
    assert _quantity(perturbation.text).kind == quantity.kind
    assert _quantity(perturbation.text).value == perturbation.new_value != quantity.value


def test_dates_have_no_value_operator():

    sentence = "Released on 2025-03-04."

    assert perturb_value(sentence, _quantity(sentence), random.Random(0)) is None


def test_conflicting_copy_differs_from_evidence():

    sentence = "Metadata used 72 KiB per shard."
    copy = conflicting_copy(sentence, _quantity(sentence), random.Random(3))

    assert copy.text != sentence
    assert _quantity(copy.text).value == copy.new_value != 72


# ============================================================
# POLARITY
# ============================================================

@pytest.mark.parametrize(
    "sentence, expected",
    [
        ("The fused path was not usable.", "The fused path was usable."),
        ("The fused path was usable.", "The fused path was not usable."),
        ("The first attempt failed.", "The first attempt succeeded."),
        ("The kernel was not working.", "The kernel was working."),
        ("The pool was fully available.", "The pool was not available."),
    ],
)
def test_polarity_swap(sentence, expected):

    perturbation = perturb_polarity(sentence, _quantity(sentence), random.Random(0))

    assert perturbation.text == expected
    assert _quantity(expected).value == perturbation.new_value != perturbation.old_value


def test_polarity_swap_not_read_back_is_dropped():

    # "is available" is not in the parsing lists, so the swap
    # result would carry no detectable polarity.
    sentence = "The pool is unavailable."

    assert perturb_polarity(sentence, _quantity(sentence), random.Random(0)) is None


# ============================================================
# SUBJECT SWAP
# ============================================================

def test_find_subject():

    sentence = "The checkpoint-index memory overhead was exactly 72 KiB per shard."
    start, end = find_subject(sentence)

    assert sentence[start:end] == "The checkpoint-index memory overhead"


@pytest.mark.parametrize(
    "sentence",
    [
        "exactly 72 KiB was used.",                      # no capitalised subject
        "In 2025 the cache used 72 KiB.",                # digits in the subject
        "Memory: the cache used 72 KiB.",                # punctuation before the verb
    ],
)
def test_find_subject_not_applicable(sentence):

    assert find_subject(sentence) is None


def test_swap_subject_keeps_value_and_changes_subject():

    sentence = "The checkpoint index used 72 KiB per shard."
    others = [
        "The optimizer state was stored on the CPU.",
        "The tokenizer is shared across models.",
        sentence,
    ]

    perturbation = swap_subject(sentence, _quantity(sentence), others, random.Random(1))

    assert perturbation.old_value == "The checkpoint index"
    assert perturbation.new_value in {"The optimizer state", "The tokenizer"}
    assert perturbation.text.startswith(perturbation.new_value)
    assert _quantity(perturbation.text).value == 72


def test_swap_subject_needs_another_subject():

    sentence = "The checkpoint index used 72 KiB per shard."

    assert swap_subject(sentence, _quantity(sentence), [sentence], random.Random(0)) is None
