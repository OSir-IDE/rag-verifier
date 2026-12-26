"""
Generator defects found by the quality check on the development pilot
(PREREGISTRATION_EVAL.md, amendment 11). Each test reproduces one.
"""

import random
from collections import Counter

import pytest

from evalgen.build import GenerationConfig, _DocumentView, _construct, default_quotas, generate
from evalgen.detector import detect, sentence_candidate
from evalgen.documents import Document, split_sentences
from evalgen.operators import find_subject, perturb_polarity, perturb_value, swap_subject


FILLER = [
    "The authors are grateful for the feedback.",
    "The weights are released under a permissive license.",
    "The tokenizer was rewritten for clarity.",
    "The guide is available in the repository.",
    "The evaluation code is documented in the guide.",
    "The report was written by the authors.",
]


def _document(sentences):

    text = "\n".join(f"- {sentence}" for sentence in sentences) + "\n"

    return Document(
        doc_id="d", file="d.txt", text=text, sha256="0" * 64, url="https://example.org",
        organization="org", published="2025-06-01", accessed="2026-10-01", license="MIT",
    )


def _config():

    return GenerationConfig(seed=3, in_scope_quotas=default_quotas(10), out_of_scope_quotas=default_quotas(10))


def _item(sentences, stratum, seed=0):

    view = _DocumentView.build(_document(sentences))

    return _construct(view, 0, stratum, view.candidates[0].group, _config(), random.Random(seed))


# ============================================================
# CLAIMS THAT ARE NOT SENTENCES
# ============================================================

@pytest.mark.parametrize("sentence, reason", [
    ("25B tokens", "claim_fragment"),
    ("**+50%** in zero-shot imputation", "claim_fragment"),
    ("Produces a sequence of embeddings, one every 40 ms of audio.", "claim_fragment"),
    ('<p align="center" width="100%"> <img src="a.webp" width="600"> </p>', "claim_markup"),
    ("<!-- The prompt was added on 2025-10-07 and is used by default. -->", "claim_markup"),
    ("Mirrored test groups (2025-11-11) (@someone #28573)", "claim_changelog"),
    ("The build is 30% smaller by @a in https://github.com/x/y/pull/20694", "claim_changelog"),
])
def test_unusable_source_sentences_are_not_candidates(sentence, reason):

    document = _document([sentence, *FILLER])
    view = _DocumentView.build(document)

    assert view.candidates[0].group is None
    assert view.candidates[0].reason == reason

    items, report = generate([document], _config())

    assert not [item for item in items if item["sentence_index"] == 0]
    assert report["exclusions"][reason] == 1


@pytest.mark.parametrize("sentence", [
    "The model supports 128K token context length.",
    "**Training data:** 5T tokens",
    "Release date: February 2025",
    "Audio longer than 10 minutes will be truncated.",
])
def test_sentences_and_label_value_lines_stay_candidates(sentence):

    assert _DocumentView.build(_document([sentence, *FILLER])).candidates[0].group is not None


def test_trailing_br_is_removed():

    assert split_sentences("**Context length:** 128K tokens<br>\n**Inputs:** Text<br>\n") == [
        "**Context length:** 128K tokens", "**Inputs:** Text",
    ]


def test_sentences_split_before_bold_text():

    assert split_sentences("It costs less for long inputs. **Replay** rebuilds the state.") == [
        "It costs less for long inputs.", "**Replay** rebuilds the state.",
    ]


@pytest.mark.parametrize("text", ["It loads with 4/8-bit quantization.", "Configs with tp=4/8 were added."])
def test_bit_widths_and_settings_are_not_scores(text):

    assert detect(text) == []


# ============================================================
# NEUTRAL_SLOT: THE REMOVED FACT MUST NOT SURVIVE IN THE POOL
# ============================================================

@pytest.mark.parametrize("source, restated", [
    ("The model handled 8192 tokens.", "The model card lists 8192 context length support."),
    ("**Training data:** 5T tokens", "The training data totals five trillion tokens."),
    ("The model supports 128K tokens.", "The model was tested with a context window of 131,072."),
    ("The model supports 8K tokens.", "The model has a context length of 16,384."),
    ("The system scored 7 out of 10 on the suite.", "The system solved seven tasks and the suite has ten."),
])
def test_neutral_slot_pool_does_not_restate_the_fact(source, restated):

    for seed in range(10):
        item, _, _ = _item([source, restated, *FILLER], "neutral_slot", seed)
        assert restated not in item["pool"]


# ============================================================
# OTHER STRATA: DISTRACTORS MUST NOT CHANGE THE LABEL
# ============================================================

def test_contradiction_pool_does_not_support_the_claim():

    source = "The index handled 100 tokens."
    supports = [f"The buffer list shows {n} context length." for n in (50, 150, 200)]

    for seed in range(20):
        item, _, _ = _item([source, *supports, *FILLER], "contradiction", seed)
        value = detect(item["claim"])[0].value
        assert not any(str(value) in text.split() for text in item["pool"])


def test_same_topic_value_is_not_a_distractor_when_a_subject_is_unknown():

    source = "**Long context:** The context length is 128k tokens"
    other = "By default, the context length is 65,536 tokens."

    for seed in range(10):
        item, _, _ = _item([source, other, *FILLER], "entailment", seed)
        assert other not in item["pool"]


def test_unrelated_same_kind_value_stays_a_hard_negative():

    item, _, _ = _item(
        ["**Context length:** 128k tokens", "Pretraining used 50B tokens of code.", *FILLER], "entailment")

    assert "Pretraining used 50B tokens of code." in item["pool"]


def test_fragments_and_markup_are_not_evidence():

    noise = ["300B tokens", "Please", "<iframe src='x'></iframe>"]

    for stratum in ("entailment", "contradiction", "neutral_slot", "conflict"):
        item, _, _ = _item(["The model was pretrained on 5T tokens.", *noise, *FILLER], stratum)
        assert not set(noise) & set(item["pool"])


# ============================================================
# VALUE OPERATOR
# ============================================================

def _perturbed(sentence, seeds=20):

    quantity = sentence_candidate(sentence).quantity

    return [perturb_value(sentence, quantity, random.Random(seed)) for seed in range(seeds)]


def test_percentages_do_not_go_above_100():

    results = _perturbed("Coverage was 95% of the budget.")

    assert all(result is not None and result.new_value <= 100 for result in results)


@pytest.mark.parametrize("sentence", [
    "Coverage is 95%+ of the budget.",
    "Coverage is at least 40% of the budget.",
    "The model needs under 1GB of memory.",
    "The run used more than 20 GB of memory.",
])
def test_open_bounds_are_not_perturbed(sentence):

    # "190%+" or "under 2GB" do not contradict the original.
    assert _perturbed(sentence) == [None] * 20


def test_maximum_capacity_is_still_perturbed():

    assert None not in _perturbed("The model supports up to 128k tokens.")


def test_working_with_is_not_a_status():

    # "not working with X" does not contradict "working with X".
    activity = "These steps are needed when working with quantization."
    status = "The parser is working."

    assert perturb_polarity(activity, sentence_candidate(activity).quantity, None) is None
    assert perturb_polarity(status, sentence_candidate(status).quantity, None) is not None


# ============================================================
# SUBJECT SWAP
# ============================================================

def test_broken_subjects_are_not_found():

    assert find_subject("Support for version spec in requires a flag.") is None
    assert find_subject("Support for `spec` is experimental.") is None
    assert find_subject("These models should be used with care.") is None


def test_subject_swap_keeps_number_agreement():

    sentence = "The cache is limited to 40 tokens."
    quantity = sentence_candidate(sentence).quantity
    others = ["The weights are public.", "The datasets used here are open.", "The router was rewritten."]
    seen = Counter(
        swap_subject(sentence, quantity, others, random.Random(seed)).new_value for seed in range(20)
    )

    assert set(seen) == {"The router"}
