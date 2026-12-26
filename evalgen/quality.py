"""
Automatic checks on source sentences and evidence pools
(PREREGISTRATION_EVAL.md §7.3).

They answer the defects the quality check found on the development
pilot: fragments, markup and changelog lines used as claims, and
pools where another sentence states the fact the label says is
missing. They are lexical rules, not language understanding: they
reduce those defects, they do not rule them out.
"""

import re

from .detector import NUMBER_WORDS, POLARITY_KIND


# ============================================================
# IS THE SENTENCE USABLE AS A CLAIM?
# ============================================================

MARKUP = re.compile(r"<!--|-->|</?[a-zA-Z][^>]*>")

# Release notes: "(@user #1234)", "by @user in https://.../pull/1234".
CHANGELOG = re.compile(r"(?<!\w)@\w|#\d{2,}\b|/pull/\d+")

# "Training data: 5T tokens" names what the value is about.
LABEL = re.compile(r"^[\W_]*[A-Z][\w /()-]{1,40}:")

FIRST_LETTER = re.compile(r"[^\W\d_]")

# A sentence needs one of these (or a label). Verbs outside the list
# only cost candidates, never wrong labels.
FINITE_VERBS = frozenset(
    "is are was were be been has have had does do did can could will would may might must should "
    "achieves achieved adds added allocates allocated allows allowed completes completed consists "
    "consumed consumes contains contained costs covers decreased delivers delivered dropped enables "
    "enabled expects failed gains grew handled handles improved improves includes included increased "
    "increases introduces keeps matches measured needed needs offers operates outperforms performs "
    "processed processes produced produces provides provided ran reached reaches receives reduced "
    "reduces remains represents requires required runs scored scores selected shows showed solved "
    "solves succeeded supported supports takes took totals trains used uses worked works yields".split()
)

_LOWER_WORDS = re.compile(r"[a-z]+")


def claim_problem(sentence):

    """
    Why `sentence` cannot be a claim, or None if it can.
    """

    if MARKUP.search(sentence):
        return "claim_markup"

    if CHANGELOG.search(sentence):
        return "claim_changelog"

    if LABEL.match(sentence):
        return None

    first = FIRST_LETTER.search(sentence)

    if first is None or first.group().islower():
        return "claim_fragment"

    words = _LOWER_WORDS.findall(sentence.lower())

    if not FINITE_VERBS & set(words):
        return "claim_fragment"

    # "Produces a sequence of embeddings": the subject is missing.
    if words[0] in FINITE_VERBS and words[0].endswith("s"):
        return "claim_fragment"

    return None


# ============================================================
# DOES ANOTHER SENTENCE STATE THE SAME VALUE?
# ============================================================

_SCALES = {
    "k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12,
    "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
}

_NUMBER = re.compile(
    r"(?<![\w.,])(\d[\d,]*(?:\.\d+)?|" + "|".join(NUMBER_WORDS) + r")"
    r"(?:[\s-]*(" + "|".join(sorted(_SCALES, key=len, reverse=True)) + r"))?(?!\w)",
    re.IGNORECASE,
)

# Covers K = 1,000 against K = 1,024 (up to 1M against 1,048,576).
TOLERANCE = 0.05
TOLERANCE_FROM = 1_000

TOKEN_TOPIC = re.compile(r"\btokens?\b|\bcontext\s+(?:length|window|size)\b", re.IGNORECASE)


def numbers_in(text):

    """
    Every number in `text`, whatever its unit or spelling
    ("8192", "128K", "five trillion").
    """

    values = []

    for match in _NUMBER.finditer(text):
        number, scale = match.group(1).lower().rstrip(","), (match.group(2) or "").lower()
        value = NUMBER_WORDS[number] if number in NUMBER_WORDS else float(number.replace(",", ""))
        values.append(value * _SCALES.get(scale, 1))

    return values


def _same(a, b):

    if min(a, b) >= TOLERANCE_FROM:
        return abs(a - b) <= TOLERANCE * max(a, b)

    return a == b


def mentions_value(text, quantity):

    """
    True if `text` contains every number of `quantity`, in any format.
    """

    if quantity.kind == POLARITY_KIND:
        return False

    if isinstance(quantity.value, str):
        wanted = numbers_in(quantity.value)
    elif isinstance(quantity.value, tuple):
        wanted = quantity.value
    else:
        wanted = (quantity.value,)

    found = numbers_in(text)

    return bool(wanted) and all(any(_same(value, other) for other in found) for value in wanted)


def fills_slot(text, quantity):

    """
    True if `text` may still give the value removed from a
    neutral_slot pool: the same numbers, or for token counts any
    number next to tokens or context length.
    """

    if mentions_value(text, quantity):
        return True

    return quantity.kind == "tokens" and bool(TOKEN_TOPIC.search(text)) and bool(numbers_in(text))
