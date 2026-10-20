from .parsing import (
    extract_anchor,
    comparable_values,
)


VALID_VERDICTS = {
    "entailment",
    "contradiction",
    "neutral",
}


def symbolic_verdict(
    claim,
    evidence,
    relation_match,
):

    """
    Perform deterministic factual-value comparison.

    relation_match must already be decided by the
    semantic relation verifier.

    Returns a dictionary with:
        verdict
        anchor_kind
        target_value
        evidence_values
        decision_stage
    """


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

            "decision_stage":
                "unsupported_anchor_type",
        }


    evidence_values = comparable_values(
        evidence,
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
                evidence_values,

            "decision_stage":
                "relation_match_but_no_value",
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

        "decision_stage":
            "symbolic_mismatch",
    }
