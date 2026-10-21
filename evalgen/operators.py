"""
Perturbation operators (PREREGISTRATION_EVAL.md §8).

Every operator is a pure function of its inputs and of the
`random.Random` it receives (never the global random state), and
returns a Perturbation or None when it does not apply.

After perturbing, the new sentence is checked with the detector:
it must still carry exactly one quantity of the same group, with
the new value. A failed check returns None ("operator not
applicable"), so a label is never attached to a sentence the
generator cannot read back.
"""

import re
from dataclasses import dataclass

from .detector import (
    MAGNITUDE_SUFFIX,
    MAGNITUDES,
    NUMBER_WORDS,
    POLARITY_KIND,
    sentence_candidate,
)


# Fixed sets from §8.
K_RANGE_STEPS = (1, 2, 3)
SCALE_FACTORS = (0.5, 1.5, 2)

# Polarity swaps, from phrases of rag_verifier.parsing lists to
# their opposite. A swap is kept only if the detector reads the
# opposite polarity back, so the stratum stays within those lists.
POLARITY_SWAPS = {
    "not usable": "usable",
    "unusable": "usable",
    "not available": "available",
    "unavailable": "available",
    "did not work": "worked",
    "didn't work": "worked",
    "failed": "succeeded",
    "not working": "working",
    "fully available": "not available",
    "was usable": "was not usable",
    "is usable": "is not usable",
    "was available": "was not available",
    "successfully selected": "not selected",
    "working": "not working",
    "succeeded": "failed",
}

# Verbs that end the subject phrase for the subject swap.
SUBJECT_VERBS = (
    "is", "was", "are", "were", "has", "had", "have", "reached", "scored",
    "achieved", "consumed", "consumes", "uses", "used", "requires", "required",
    "supports", "supported", "takes", "took", "needs", "needed", "grew",
    "dropped", "increased", "decreased", "improved", "reduced", "completed",
    "solved", "handles", "handled", "runs", "ran", "allocates", "allocated",
)

SUBJECT_PATTERN = re.compile(
    r"^(?P<subject>[A-Z][^,;:]*?)\s+(?P<verb>" + "|".join(SUBJECT_VERBS) + r")\b"
)

MAX_SUBJECT_WORDS = 8

_NUMBER_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?", re.IGNORECASE)

_WORDS_BY_VALUE = {value: word for word, value in NUMBER_WORDS.items()}


@dataclass(frozen=True)
class Perturbation:

    text: str
    operator: str
    old_value: object
    new_value: object


# ============================================================
# NUMBER FORMATTING
# ============================================================

def _decimals(token):

    return len(token.split(".")[1]) if "." in token else 0


def _format_like(value, token):

    """
    Render `value` in the style of `token`: same number of
    decimals, thousands separators if the token had them.
    """

    decimals = _decimals(token)
    separator = "," if "," in token else ""

    if decimals:
        return f"{value:{separator}.{decimals}f}"

    return f"{round(value):{separator}d}"


def _replace(sentence, start, end, replacement):

    return sentence[:start] + replacement + sentence[end:]


def _check(text, kind, new_value):

    candidate = sentence_candidate(text)

    if candidate.quantity is None:
        return False

    return candidate.quantity.kind == kind and candidate.quantity.value == new_value


# ============================================================
# VALUE OPERATORS
# ============================================================

_SCORE_PARTS = re.compile(
    r"^(?P<x>\d+|[a-z]+)(?P<middle>.*?)(?P<y>\d+|[a-z]+)$",
    re.IGNORECASE,
)


def _score(sentence, quantity, rng):

    x, y = quantity.value
    choices = [value for value in range(0, y + 1) if value != x]

    if not choices:
        return None

    new_x = rng.choice(choices)
    parts = _SCORE_PARTS.match(quantity.surface)

    if parts.group("x").isdigit() or new_x not in _WORDS_BY_VALUE:
        rendered = str(new_x)
    else:
        rendered = _WORDS_BY_VALUE[new_x]
        if parts.group("x")[0].isupper():
            rendered = rendered.capitalize()

    surface = rendered + parts.group("middle") + parts.group("y")

    return "score_numerator", surface, (new_x, y)


def _k_range(sentence, quantity, rng):

    lo, hi = quantity.value
    options = []

    for step in K_RANGE_STEPS:
        for direction in (-1, 1):
            for which in ("lo", "hi", "both"):
                new_lo = lo + direction * step if which in ("lo", "both") else lo
                new_hi = hi + direction * step if which in ("hi", "both") else hi
                if 0 < new_lo < new_hi and (new_lo, new_hi) != (lo, hi):
                    options.append((new_lo, new_hi))

    if not options:
        return None

    new_lo, new_hi = rng.choice(sorted(set(options)))
    tokens = list(_NUMBER_TOKEN.finditer(quantity.surface))
    first, second = tokens[0], tokens[1]

    surface = quantity.surface
    surface = _replace(surface, second.start(), second.end(), _format_like(new_hi, second.group(0)))
    surface = _replace(surface, first.start(), first.end(), _format_like(new_lo, first.group(0)))

    return "k_range_shift", surface, (_clean(new_lo), _clean(new_hi))


def _clean(value):

    value = round(value, 6)

    return int(value) if float(value).is_integer() else value


_SUFFIX = re.compile(r"^(\d[\d,]*(?:\.\d+)?)\s*" + MAGNITUDE_SUFFIX + r"?(?![a-zA-Z])")


def _scale(sentence, quantity, rng):

    token_match = _SUFFIX.match(quantity.surface)
    token = token_match.group(1)
    suffix = token_match.group(2) if quantity.kind in ("tokens", "rate") else None
    unit = MAGNITUDES.get((suffix or "").lower(), 1)

    shown = float(token.replace(",", ""))

    for factor in rng.sample(SCALE_FACTORS, len(SCALE_FACTORS)):

        rendered = _format_like(shown * factor, token)
        new_shown = float(rendered.replace(",", ""))
        new_value = _clean(new_shown * unit)

        if new_value != quantity.value and new_value > 0:
            surface = rendered + quantity.surface[len(token):]
            return "scale_factor", surface, new_value

    return None


VALUE_OPERATORS = {
    "score": _score,
    "k_range": _k_range,
    "kib": _scale,
    "tokens": _scale,
    # Out of scope (§4.2, "same constructions"): numeric kinds use
    # the same scale factors. Dates have no operator in §8.
    "rate": _scale,
    "data_size": _scale,
    "percent": _scale,
    "duration": _scale,
}


def perturb_value(sentence, quantity, rng):

    """
    Contradiction operator: change the value of a numeric quantity,
    keeping its format. None for dates and polarity.
    """

    if quantity.kind not in VALUE_OPERATORS:
        return None

    result = VALUE_OPERATORS[quantity.kind](sentence, quantity, rng)

    if result is None:
        return None

    operator, surface, new_value = result
    text = _replace(sentence, quantity.start, quantity.end, surface)

    if not _check(text, quantity.kind, new_value):
        return None

    return Perturbation(text, operator, quantity.value, new_value)


def conflicting_copy(sentence, quantity, rng):

    """
    Conflict operator: E′, a copy of the evidence with the value
    changed by the contradiction operator.
    """

    return perturb_value(sentence, quantity, rng)


# ============================================================
# POLARITY
# ============================================================

def perturb_polarity(sentence, quantity, rng):

    """
    Swap a polarity phrase with its opposite (separate, circular
    stratum). `rng` is unused but kept for a uniform interface.
    """

    if quantity.kind != POLARITY_KIND:
        return None

    replacement = POLARITY_SWAPS.get(quantity.surface.lower())

    if replacement is None:
        return None

    if quantity.surface[0].isupper():
        replacement = replacement[0].upper() + replacement[1:]

    text = _replace(sentence, quantity.start, quantity.end, replacement)
    new_value = "positive" if quantity.value == "negative" else "negative"

    if not _check(text, POLARITY_KIND, new_value):
        return None

    return Perturbation(text, "polarity_swap", quantity.value, new_value)


# ============================================================
# SUBJECT SWAP
# ============================================================

def find_subject(sentence):

    """
    Heuristic subject: from the start of the sentence to the first
    verb in SUBJECT_VERBS. Returns (start, end) or None.
    """

    match = SUBJECT_PATTERN.match(sentence)

    if match is None:
        return None

    subject = match.group("subject")

    if len(subject.split()) > MAX_SUBJECT_WORDS or any(ch.isdigit() for ch in subject):
        return None

    return match.start("subject"), match.end("subject")


def swap_subject(sentence, quantity, other_sentences, rng):

    """
    Neutral (wrong subject): replace the subject with the subject of
    another sentence of the same document. The caller must make sure
    no evidence in the pool gives a value for the new subject.
    """

    span = find_subject(sentence)

    if span is None or quantity.start < span[1]:
        return None

    subject = sentence[span[0]:span[1]]

    others = sorted({
        other[slice(*find_subject(other))]
        for other in other_sentences
        if find_subject(other) is not None
    })
    others = [other for other in others if other.lower() != subject.lower()]

    if not others:
        return None

    new_subject = rng.choice(others)
    text = _replace(sentence, span[0], span[1], new_subject)

    candidate = sentence_candidate(text)

    if candidate.quantity is None or candidate.quantity.value != quantity.value:
        return None

    return Perturbation(text, "subject_swap", subject, new_subject)
