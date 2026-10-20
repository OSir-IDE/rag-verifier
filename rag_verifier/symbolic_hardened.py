import re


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


def _phrase_pattern(
    phrase,
):

    return (
        r"(?<!\w)"
        +
        re.escape(
            phrase
        )
        +
        r"(?!\w)"
    )


def _find_phrase_spans(
    text,
    phrases,
):

    spans = []


    for phrase in phrases:

        for match in re.finditer(
            _phrase_pattern(
                phrase
            ),

            text,

            flags=re.IGNORECASE,
        ):

            spans.append(
                (
                    match.start(),
                    match.end(),
                    phrase,
                )
            )


    return spans


def _overlap(
    a_start,
    a_end,
    b_start,
    b_end,
):

    return (
        a_start
        <
        b_end

        and

        b_start
        <
        a_end
    )


def extract_anchor(
    text,
):

    text = normalize_space(
        text
    )


    # --------------------------------------------------------
    # SCORE
    # --------------------------------------------------------

    match = re.search(
        r"\b"
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s*(?:/|out\s+of)\s*"
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\b",

        text,

        flags=re.IGNORECASE,
    )


    if match:

        return {
            "kind":
                "score",

            "surface":
                match.group(
                    0
                ),

            "value":
                (
                    parse_number(
                        match.group(
                            1
                        )
                    ),

                    parse_number(
                        match.group(
                            2
                        )
                    ),
                ),
        }


    # --------------------------------------------------------
    # k-RANGE
    # --------------------------------------------------------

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
                match.group(
                    0
                ),

            "value":
                (
                    int(
                        match.group(
                            1
                        )
                    ),

                    int(
                        match.group(
                            2
                        )
                    ),
                ),
        }


    # --------------------------------------------------------
    # KiB
    # --------------------------------------------------------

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
                match.group(
                    0
                ),

            "value":
                float(
                    match.group(
                        1
                    )
                ),
        }


    # --------------------------------------------------------
    # TOKEN VALUE
    #
    # Deliberately does NOT equate:
    #
    #     8192 tokens
    #
    # with:
    #
    #     8k tokens
    #
    # because that requires an explicit approximation policy.
    # --------------------------------------------------------

    matches = list(
        re.finditer(
            r"(\d[\d,]*)\s+"
            r"(?:context\s+)?tokens\b",

            text,

            flags=re.IGNORECASE,
        )
    )


    if matches:

        match = matches[
            -1
        ]


        return {
            "kind":
                "token_value",

            "surface":
                match.group(
                    0
                ),

            "value":
                int(
                    match.group(
                        1
                    )
                    .replace(
                        ",",
                        "",
                    )
                ),
        }


    # --------------------------------------------------------
    # POLARITY
    # --------------------------------------------------------

    negative = _find_phrase_spans(
        text,
        NEGATIVE_POLARITY_PHRASES,
    )


    if negative:

        # Longest match first.
        negative.sort(
            key=lambda x:
                (
                    x[1]
                    -
                    x[0]
                ),

            reverse=True,
        )


        return {
            "kind":
                "polarity",

            "surface":
                text[
                    negative[
                        0
                    ][
                        0
                    ]:
                    negative[
                        0
                    ][
                        1
                    ]
                ],

            "value":
                "negative",
        }


    positive = _find_phrase_spans(
        text,
        POSITIVE_POLARITY_PHRASES,
    )


    if positive:

        positive.sort(
            key=lambda x:
                (
                    x[1]
                    -
                    x[0]
                ),

            reverse=True,
        )


        return {
            "kind":
                "polarity",

            "surface":
                text[
                    positive[
                        0
                    ][
                        0
                    ]:
                    positive[
                        0
                    ][
                        1
                    ]
                ],

            "value":
                "positive",
        }


    return None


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


    # --------------------------------------------------------
    # SCORE
    #
    # No ratio reduction:
    #
    #   5/10 != 1/2
    #
    # because benchmark denominators can encode distinct
    # experimental objects.
    # --------------------------------------------------------

    if kind == "score":

        matches = re.finditer(
            r"\b"
            r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
            r"\s*(?:/|out\s+of)\s*"
            r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
            r"\b",

            text,

            flags=re.IGNORECASE,
        )


        for match in matches:

            a = parse_number(
                match.group(
                    1
                )
            )


            b = parse_number(
                match.group(
                    2
                )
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


    # --------------------------------------------------------
    # k-RANGE
    # --------------------------------------------------------

    elif kind == "k_range":

        for match in re.finditer(
            r"\b(\d+)\s*k\s*"
            r"(?:to|[-–—])\s*"
            r"(\d+)\s*k\b",

            text,

            flags=re.IGNORECASE,
        ):

            values.append(
                (
                    int(
                        match.group(
                            1
                        )
                    ),

                    int(
                        match.group(
                            2
                        )
                    ),
                )
            )


    # --------------------------------------------------------
    # KiB
    # --------------------------------------------------------

    elif kind == "kib":

        for match in re.finditer(
            r"(\d+(?:\.\d+)?)"
            r"\s*KiB\b",

            text,

            flags=re.IGNORECASE,
        ):

            values.append(
                float(
                    match.group(
                        1
                    )
                )
            )


    # --------------------------------------------------------
    # TOKEN VALUE
    # --------------------------------------------------------

    elif kind == "token_value":

        for match in re.finditer(
            r"(\d[\d,]*)\s+"
            r"(?:context\s+)?tokens\b",

            text,

            flags=re.IGNORECASE,
        ):

            values.append(
                int(
                    match.group(
                        1
                    )
                    .replace(
                        ",",
                        "",
                    )
                )
            )


    # --------------------------------------------------------
    # POLARITY — boundary aware + overlap aware
    # --------------------------------------------------------

    elif kind == "polarity":

        negative_spans = _find_phrase_spans(
            text,
            NEGATIVE_POLARITY_PHRASES,
        )


        positive_spans = _find_phrase_spans(
            text,
            POSITIVE_POLARITY_PHRASES,
        )


        if negative_spans:

            values.append(
                "negative"
            )


        independent_positive = []


        for p_start, p_end, p_phrase in positive_spans:

            overlaps_negative = any(

                _overlap(
                    p_start,
                    p_end,
                    n_start,
                    n_end,
                )

                for n_start, n_end, _
                in negative_spans
            )


            if not overlaps_negative:

                independent_positive.append(
                    (
                        p_start,
                        p_end,
                        p_phrase,
                    )
                )


        if independent_positive:

            values.append(
                "positive"
            )


    # preserve order but remove duplicates
    deduped = []


    for value in values:

        if value not in deduped:

            deduped.append(
                value
            )


    return deduped


def symbolic_verdict(
    claim,
    evidence,
    relation_match,
    evidence_span=None,
):

    signature = extract_anchor(
        claim
    )


    if signature is None:

        return {
            "verdict":
                "neutral",

            "anchor_kind":
                None,

            "target_value":
                None,

            "evidence_values":
                [],

            "comparison_text":
                evidence_span
                or
                evidence,

            "decision_stage":
                "unsupported_anchor_type",
        }


    comparison_text = (
        evidence_span.strip()

        if (
            isinstance(
                evidence_span,
                str,
            )
            and
            evidence_span.strip()
        )

        else evidence
    )


    evidence_values = comparable_values(
        comparison_text,
        signature,
    )


    target_value = signature[
        "value"
    ]


    if not relation_match:

        return {
            "verdict":
                "neutral",

            "anchor_kind":
                signature[
                    "kind"
                ],

            "target_value":
                target_value,

            "evidence_values":
                evidence_values,

            "comparison_text":
                comparison_text,

            "decision_stage":
                "relation_abstain",
        }


    if len(
        evidence_values
    ) == 0:

        return {
            "verdict":
                "neutral",

            "anchor_kind":
                signature[
                    "kind"
                ],

            "target_value":
                target_value,

            "evidence_values":
                [],

            "comparison_text":
                comparison_text,

            "decision_stage":
                "relation_match_but_no_value",
        }


    # If no localized span exists and the sentence contains
    # several DISTINCT candidate values for the same anchor
    # type, fail closed instead of cherry-picking one.
    if (
        not (
            isinstance(
                evidence_span,
                str,
            )
            and
            evidence_span.strip()
        )
        and
        len(
            evidence_values
        )
        >
        1
    ):

        return {
            "verdict":
                "neutral",

            "anchor_kind":
                signature[
                    "kind"
                ],

            "target_value":
                target_value,

            "evidence_values":
                evidence_values,

            "comparison_text":
                comparison_text,

            "decision_stage":
                "ambiguous_multiple_values",
        }


    if target_value in evidence_values:

        return {
            "verdict":
                "entailment",

            "anchor_kind":
                signature[
                    "kind"
                ],

            "target_value":
                target_value,

            "evidence_values":
                evidence_values,

            "comparison_text":
                comparison_text,

            "decision_stage":
                "symbolic_match",
        }


    return {
        "verdict":
            "contradiction",

        "anchor_kind":
            signature[
                "kind"
            ],

        "target_value":
            target_value,

        "evidence_values":
            evidence_values,

        "comparison_text":
            comparison_text,

        "decision_stage":
            "symbolic_mismatch",
    }
