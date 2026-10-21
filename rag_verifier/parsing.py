import re
from decimal import Decimal


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


NEGATIVE_POLARITY_PHRASES = [
    "not usable",
    "unusable",
    "not available",
    "unavailable",
    "did not work",
    "didn't work",
    "failed",
    "not working",
]


POSITIVE_POLARITY_PHRASES = [
    "fully available",
    "was usable",
    "is usable",
    "was available",
    "successfully selected",
    "working",
    "succeeded",
]


# X/Y or "X out of Y". A slash pair that is part of a
# three-part slash date (3/4/2025) is not a score.
SCORE_PATTERN = (
    r"(?<![/\w])"
    r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"\s*(?:/|out\s+of)\s*"
    r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"\b"
    r"(?!\s*/\s*\d)"
)


# Token counts: "8,192 tokens" (plain) or "128K tokens", "3.9T tokens",
# "1M token", "32k-token" (magnitude suffix, v0.2.1). Suffixes are
# decimal: 128K = 128,000, not 131,072.
TOKEN_PATTERN = (
    r"(\d[\d,]*)\s+"
    r"(?:context\s+)?tokens\b"
)

SUFFIXED_TOKEN_PATTERN = (
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*([kmbt])(?:\s+|-)?"
    r"(?:context\s+)?tokens?\b"
)

TOKEN_MAGNITUDES = {
    "k": 10 ** 3,
    "m": 10 ** 6,
    "b": 10 ** 9,
    "t": 10 ** 12,
}


def _token_counts(text):

    """
    Every token count in `text` as (start, surface, value), in text
    order, in both the plain and the suffixed form.
    """

    found = []

    for match in re.finditer(TOKEN_PATTERN, text, flags=re.IGNORECASE):
        found.append((match.start(), match.group(0), int(match.group(1).replace(",", ""))))

    for match in re.finditer(SUFFIXED_TOKEN_PATTERN, text, flags=re.IGNORECASE):
        value = Decimal(match.group(1)) * TOKEN_MAGNITUDES[match.group(2).lower()]
        found.append((match.start(), match.group(0), int(value) if value == value.to_integral() else float(value)))

    return sorted(found, key=lambda count: count[0])


def normalize_space(text):

    return " ".join(
        str(text)
        .strip()
        .split()
    )


def parse_number(text):

    text = (
        str(text)
        .strip()
        .lower()
        .replace(
            ",",
            "",
        )
    )


    if text in NUMBER_WORDS:

        return NUMBER_WORDS[
            text
        ]


    try:

        return int(
            text
        )

    except Exception:

        return None


def _phrase_pattern(phrase):

    # Whole-phrase match: "working" must not match
    # inside "networking".
    return (
        r"(?<!\w)"
        +
        re.escape(
            phrase
        )
        +
        r"(?!\w)"
    )


def _is_negated(
    text,
    start,
):

    # A positive phrase right after "not", "never" or
    # "n't" ("not fully available", "never succeeded")
    # carries no polarity: a partial negation is neither
    # positive nor negative.
    return re.search(
        r"(?:(?<!\w)(?:not|never)|n['’]t)\s+$",
        text[
            :start
        ],
    ) is not None


def extract_anchor(text):

    text = normalize_space(
        text
    )


    # ========================================================
    # SCORE
    # ========================================================

    matches = list(
        re.finditer(
            SCORE_PATTERN,

            text,

            flags=re.IGNORECASE,
        )
    )


    # An explicit "X out of Y" wins over a bare X/Y,
    # which may be a date or a ratio.
    out_of = [
        match

        for match
        in matches

        if "/" not in match.group(0)
    ]


    match = (
        out_of[0]

        if out_of

        else (
            matches[0]

            if matches

            else None
        )
    )


    if match:

        return {
            "kind":
                "score",

            "surface":
                match.group(0),

            "value":
                (
                    parse_number(
                        match.group(1)
                    ),

                    parse_number(
                        match.group(2)
                    ),
                ),
        }


    # ========================================================
    # k-RANGE
    # ========================================================

    match = re.search(
        r"\b(\d+)\s*k\s*"
        r"(?:to|[-–—])\s*"
        r"(\d+)\s*k\b",

        text,

        flags=re.IGNORECASE,
    )


    if match:

        return {
            "kind":
                "k_range",

            "surface":
                match.group(0),

            "value":
                (
                    int(
                        match.group(1)
                    ),

                    int(
                        match.group(2)
                    ),
                ),
        }


    # ========================================================
    # KiB
    # ========================================================

    match = re.search(
        r"(\d+(?:\.\d+)?)"
        r"\s*KiB\b",

        text,

        flags=re.IGNORECASE,
    )


    if match:

        return {
            "kind":
                "kib",

            "surface":
                match.group(0),

            "value":
                float(
                    match.group(1)
                ),
        }


    # ========================================================
    # TOKEN VALUE
    # ========================================================

    counts = _token_counts(
        text
    )


    if counts:

        _, surface, value = counts[
            -1
        ]


        return {
            "kind":
                "token_value",

            "surface":
                surface,

            "value":
                value,
        }


    # ========================================================
    # POLARITY
    # ========================================================

    lower = text.lower()


    for phrase in (
        NEGATIVE_POLARITY_PHRASES
    ):

        if re.search(
            _phrase_pattern(
                phrase
            ),
            lower,
        ):

            return {
                "kind":
                    "polarity",

                "surface":
                    phrase,

                "value":
                    "negative",
            }


    for phrase in (
        POSITIVE_POLARITY_PHRASES
    ):

        if any(
            not _is_negated(
                lower,
                match.start(),
            )

            for match
            in re.finditer(
                _phrase_pattern(
                    phrase
                ),
                lower,
            )
        ):

            return {
                "kind":
                    "polarity",

                "surface":
                    phrase,

                "value":
                    "positive",
            }


    return None


def mask_anchor(
    claim,
    signature,
):

    surface = signature[
        "surface"
    ]


    # The surface comes from the whitespace-normalized
    # claim, so any whitespace run in the original claim
    # must match a single space in the surface.
    pattern = r"\s+".join(
        re.escape(
            token
        )

        for token
        in surface.split()
    )


    if signature[
        "kind"
    ] == "polarity":

        pattern = (
            r"(?<!\w)"
            +
            pattern
            +
            r"(?!\w)"
        )


    match = re.search(
        pattern,

        claim,

        flags=re.IGNORECASE,
    )


    if match is None:

        raise ValueError(
            "Could not mask anchor.\n"
            f"Claim: {claim}\n"
            f"Signature: {signature}"
        )


    return (
        claim[
            :match.start()
        ]
        +
        "<ANCHOR>"
        +
        claim[
            match.end():
        ]
    )


def _phrase_spans(
    text,
    phrases,
):

    return [
        (
            match.start(),
            match.end(),
        )

        for phrase
        in phrases

        for match
        in re.finditer(
            _phrase_pattern(
                phrase
            ),
            text,
        )
    ]


def comparable_values(
    text,
    signature,
):

    kind = signature[
        "kind"
    ]


    text = normalize_space(
        text
    )


    values = []


    # ========================================================
    # SCORE
    # ========================================================

    if kind == "score":

        matches = re.finditer(
            SCORE_PATTERN,

            text,

            flags=re.IGNORECASE,
        )


        for match in matches:

            a = parse_number(
                match.group(1)
            )


            b = parse_number(
                match.group(2)
            )


            if (
                a is not None
                and
                b is not None
            ):

                values.append(
                    (
                        a,
                        b,
                    )
                )


    # ========================================================
    # RANGE
    # ========================================================

    elif kind == "k_range":

        matches = re.finditer(
            r"\b(\d+)\s*k\s*"
            r"(?:to|[-–—])\s*"
            r"(\d+)\s*k\b",

            text,

            flags=re.IGNORECASE,
        )


        for match in matches:

            values.append(
                (
                    int(
                        match.group(1)
                    ),

                    int(
                        match.group(2)
                    ),
                )
            )


    # ========================================================
    # KiB
    # ========================================================

    elif kind == "kib":

        matches = re.finditer(
            r"(\d+(?:\.\d+)?)"
            r"\s*KiB\b",

            text,

            flags=re.IGNORECASE,
        )


        for match in matches:

            values.append(
                float(
                    match.group(1)
                )
            )


    # ========================================================
    # TOKEN VALUE
    # ========================================================

    elif kind == "token_value":

        for _, _, value in _token_counts(
            text
        ):

            values.append(
                value
            )


    # ========================================================
    # POLARITY
    # ========================================================

    elif kind == "polarity":

        lower = text.lower()


        negative_spans = _phrase_spans(
            lower,
            NEGATIVE_POLARITY_PHRASES,
        )


        positive_spans = [
            (
                p_start,
                p_end,
            )

            for p_start, p_end
            in _phrase_spans(
                lower,
                POSITIVE_POLARITY_PHRASES,
            )

            if not _is_negated(
                lower,
                p_start,
            )
        ]


        if negative_spans:

            values.append(
                "negative"
            )


        # A positive phrase inside a negative one
        # ("working" in "not working") is not a
        # positive statement.
        if any(
            not any(
                n_start <= p_start
                and
                p_end <= n_end

                for n_start, n_end
                in negative_spans
            )

            for p_start, p_end
            in positive_spans
        ):

            values.append(
                "positive"
            )


    return values
