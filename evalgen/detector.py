"""
Quantity detector for the evaluation generator.

Written independently from rag_verifier.parsing and deliberately
broader (e.g. "2K–5K", "8K tokens", "7 of 10"), so the generated
set also contains formats the pipeline may not parse.

The only shared piece is the polarity phrase lists, imported from
rag_verifier.parsing on purpose: the polarity stratum is circular
by construction (PREREGISTRATION_EVAL.md §4.2) and the lists must
not drift apart.

Kinds:

    in scope       score, k_range, kib, tokens
    out of scope   date, rate, data_size, percent, duration
    separate       polarity
"""

import re
from dataclasses import dataclass

from rag_verifier.parsing import (
    NEGATIVE_POLARITY_PHRASES,
    POSITIVE_POLARITY_PHRASES,
)


IN_SCOPE_KINDS = ("score", "k_range", "kib", "tokens")

OUT_OF_SCOPE_KINDS = ("date", "rate", "data_size", "percent", "duration")

POLARITY_KIND = "polarity"


NUMBER_WORDS = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}

_WORD = "|".join(NUMBER_WORDS)
_COUNT = rf"(\d{{1,4}}|{_WORD})"
_NUM = r"(\d[\d,]*(?:\.\d+)?)"
# Not preceded by a word character, a decimal point or a
# thousands separator (so "1,024" is never read as "024").
_START = r"(?<![\w.,])"
_DASH = r"(?:-|–|—|to)"

MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|"
    "november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)


@dataclass(frozen=True)
class Quantity:

    kind: str
    value: object
    start: int
    end: int
    surface: str
    # (start, end) of each number inside `surface`, in order
    # ("7 out of 10" -> the spans of "7" and "10"), and the magnitude
    # suffix of a token count ("T" in "3.9T tokens"). Operators edit
    # these spans instead of searching the surface again.
    numbers: tuple = ()
    magnitude: object = None

    @property
    def in_scope(self):

        return self.kind in IN_SCOPE_KINDS


def _number(text):

    text = text.replace(",", "")

    if text.lower() in NUMBER_WORDS:
        return NUMBER_WORDS[text.lower()]

    value = float(text)

    return int(value) if value.is_integer() else value


# Magnitude suffixes of token counts ("8K", "50B", "3.9T"). By
# convention K = 1,000 (so "8K tokens" is 8,000, not 8,192).
MAGNITUDES = {
    "k": 1_000,
    "m": 1_000_000,
    "b": 1_000_000_000,
    "t": 1_000_000_000_000,
}

# Named group, so detect() can tell it apart from the number groups.
MAGNITUDE_SUFFIX = "(?P<magnitude>[" + "".join(f"{s}{s.upper()}" for s in MAGNITUDES) + "])"


def _scaled(number, suffix):

    if not suffix:
        return number

    # Round away float noise (3.9 x 10^12 must be 3,900,000,000,000).
    value = round(number * MAGNITUDES[suffix.lower()], 6)

    return int(value) if float(value).is_integer() else value


# ============================================================
# PATTERNS
# ============================================================
#
# (kind, compiled pattern, value function). Listed in priority
# order: when two matches overlap, the earlier kind wins. Every
# unnamed group is a number; the only named group is the magnitude.

def _score_value(match):

    x, y = _number(match.group(1)), _number(match.group(2))

    # A score counts correct items out of a total.
    if y == 0 or x > y:
        return None

    return (x, y)


PATTERNS = [
    (
        "date",
        re.compile(
            r"\b\d{4}-\d{2}-\d{2}\b"
            r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
            rf"|\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b"
            rf"|\b\d{{1,2}}\s+(?:{MONTHS})\.?\s+\d{{4}}\b"
            rf"|\b(?:{MONTHS})\.?\s+\d{{4}}\b",
            re.IGNORECASE,
        ),
        lambda match: match.group(0),
    ),
    (
        "k_range",
        re.compile(
            rf"{_START}{_NUM}\s*[kK]?\s*{_DASH}\s*{_NUM}\s*[kK]\b",
        ),
        lambda match: (_number(match.group(1)), _number(match.group(2))),
    ),
    (
        "score",
        re.compile(
            # "4/8-bit" and "tp=4/8" are settings, not scores.
            rf"(?<![\w/.,=]){_COUNT}\s*(?:/|out\s+of|of)\s*{_COUNT}(?![\w/,]|\.\d|[\s-]?bits?\b)",
            re.IGNORECASE,
        ),
        _score_value,
    ),
    (
        "kib",
        re.compile(rf"{_START}{_NUM}\s*(?:KiB|kibibytes?)\b"),
        lambda match: _number(match.group(1)),
    ),
    (
        "rate",
        re.compile(
            rf"{_START}{_NUM}\s*{MAGNITUDE_SUFFIX}?\s*tokens?\s*(?:/\s*s(?:ec)?\b|per\s+second\b)",
            re.IGNORECASE,
        ),
        lambda match: _scaled(_number(match.group(1)), match.group(2)),
    ),
    (
        "tokens",
        re.compile(
            rf"{_START}{_NUM}\s*{MAGNITUDE_SUFFIX}?(?:\s*|-)(?:context\s+)?tokens?\b",
            re.IGNORECASE,
        ),
        lambda match: _scaled(_number(match.group(1)), match.group(2)),
    ),
    (
        "data_size",
        re.compile(rf"{_START}{_NUM}\s*(?:KB|kB|MB|GB|TB|MiB|GiB|TiB)\b"),
        lambda match: _number(match.group(1)),
    ),
    (
        "percent",
        re.compile(rf"{_START}{_NUM}\s*(?:%|percent\b)", re.IGNORECASE),
        lambda match: _number(match.group(1)),
    ),
    (
        "duration",
        # A bare "s" needs a space, so "2020s" is not 2020 seconds.
        re.compile(
            rf"{_START}{_NUM}\s*(?:ms|milliseconds?|secs?|seconds?|minutes?|hours?)\b"
            rf"|{_START}{_NUM}\s+s\b",
            re.IGNORECASE,
        ),
        lambda match: _number(match.group(1) or match.group(2)),
    ),
]


def _phrase_pattern(phrases):

    alternatives = sorted(phrases, key=len, reverse=True)

    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(phrase) for phrase in alternatives) + r")(?!\w)",
        re.IGNORECASE,
    )


NEGATIVE_PATTERN = _phrase_pattern(NEGATIVE_POLARITY_PHRASES)

POSITIVE_PATTERN = _phrase_pattern(POSITIVE_POLARITY_PHRASES)

NEGATOR_BEFORE = re.compile(r"(?:(?<!\w)(?:not|never)|n['’]t)\s+$", re.IGNORECASE)


# ============================================================
# DETECTION
# ============================================================

def _overlaps(a, b):

    return a.start < b.end and b.start < a.end


def detect(text):

    """
    All non-overlapping quantities in `text`, sorted by position.
    Overlaps are resolved by PATTERNS order, then by position.
    """

    accepted = []

    candidates = []

    for priority, (kind, pattern, value_fn) in enumerate(PATTERNS):

        magnitude_group = pattern.groupindex.get("magnitude")

        for match in pattern.finditer(text):

            value = value_fn(match)

            if value is None:
                continue

            numbers = tuple(
                (match.start(group) - match.start(), match.end(group) - match.start())
                for group in range(1, pattern.groups + 1)
                if group != magnitude_group and match.group(group) is not None
            )

            candidates.append((priority, match.start(), Quantity(
                kind=kind,
                value=value,
                start=match.start(),
                end=match.end(),
                surface=match.group(0),
                numbers=numbers,
                magnitude=match.group(magnitude_group) if magnitude_group else None,
            )))

    for _, _, quantity in sorted(candidates, key=lambda item: (item[0], item[1])):

        if not any(_overlaps(quantity, other) for other in accepted):
            accepted.append(quantity)

    for pattern, value in ((NEGATIVE_PATTERN, "negative"), (POSITIVE_PATTERN, "positive")):

        for match in pattern.finditer(text):

            quantity = Quantity(POLARITY_KIND, value, match.start(), match.end(), match.group(0))

            if any(_overlaps(quantity, other) for other in accepted):
                continue

            # "not fully available" carries no clear polarity.
            if value == "positive" and NEGATOR_BEFORE.search(text[:match.start()]):
                continue

            accepted.append(quantity)

    return sorted(accepted, key=lambda quantity: quantity.start)


# ============================================================
# SENTENCE CANDIDATES
# ============================================================

@dataclass(frozen=True)
class Candidate:

    group: str          # "in_scope" | "out_of_scope" | "polarity" | None
    quantity: object    # the Quantity to perturb, or None
    reason: str         # why the sentence is (not) a candidate


def sentence_candidate(sentence):

    """
    Classify a sentence for the generator and the feasibility pilot.

    One sentence yields at most one claim, so it must carry exactly
    one quantity of its group; anything else is not a candidate.
    """

    quantities = detect(sentence)

    in_scope = [q for q in quantities if q.kind in IN_SCOPE_KINDS]
    out_of_scope = [q for q in quantities if q.kind in OUT_OF_SCOPE_KINDS]
    polarity = [q for q in quantities if q.kind == POLARITY_KIND]

    if len(in_scope) == 1:
        return Candidate("in_scope", in_scope[0], "one_in_scope_quantity")

    if len(in_scope) > 1:
        return Candidate(None, None, "multiple_in_scope_quantities")

    if len(out_of_scope) == 1:
        return Candidate("out_of_scope", out_of_scope[0], "one_out_of_scope_quantity")

    if len(out_of_scope) > 1:
        return Candidate(None, None, "multiple_out_of_scope_quantities")

    if len(polarity) == 1:
        return Candidate("polarity", polarity[0], "one_polarity_phrase")

    if len(polarity) > 1:
        return Candidate(None, None, "multiple_polarity_phrases")

    return Candidate(None, None, "no_quantity")
