def _safe_get(
    obj,
    *keys,
    default=None,
):
    """
    Safe nested-dictionary access.
    """

    current = obj

    for key in keys:

        if not isinstance(
            current,
            dict,
        ):
            return default

        if key not in current:
            return default

        current = current[
            key
        ]

    return current


def classify_relation_failure(
    relation_metadata,
):
    """
    Diagnostic only.

    Returns a human-readable label for the earliest / most
    informative rejection point.

    This function DOES NOT influence the verifier decision.
    """

    if not isinstance(
        relation_metadata,
        dict,
    ):
        return "missing_relation_metadata"


    current_slot = relation_metadata.get(
        "current_slot"
    )


    if current_slot is False:
        return "no_candidate_slot"


    semantic = relation_metadata.get(
        "semantic_slot",
        {},
    )


    decomposition = relation_metadata.get(
        "decomposition",
        {},
    )


    soft = relation_metadata.get(
        "soft_relation",
        {},
    )


    D = relation_metadata.get(
        "D_soft_slot"
    )


    rescue = relation_metadata.get(
        "rescue_condition"
    )


    E = relation_metadata.get(
        "E_consistency_slot"
    )


    if E is True:
        return "accepted_relation"


    if decomposition.get(
        "valid"
    ) is False:
        return "rigid_decomposition_invalid"


    subject_soft = soft.get(
        "subject_compatibility"
    )


    attribute_soft = soft.get(
        "attribute_compatibility"
    )


    if D is False:

        if subject_soft in {
            "different",
            "uncertain",
        }:

            if attribute_soft in {
                "different",
                "insufficient",
            }:

                return (
                    "soft_subject_and_attribute_rejection"
                )

            return "soft_subject_rejection"


        if attribute_soft in {
            "different",
            "insufficient",
        }:

            return "soft_attribute_rejection"


        return "soft_relation_rejection"


    if rescue is False:
        return "rescue_not_triggered"


    return "relation_rejected_unspecified"


def flatten_evidence_result(
    case_name,
    aggregate_result,
    evidence_row,
):
    """
    Convert one Top-k evidence decision into a flat diagnostic row.
    """

    result = evidence_row.get(
        "result",
        {}
    )


    metadata = result.get(
        "metadata",
        {}
    )


    relation_metadata = metadata.get(
        "relation_metadata",
        {}
    )


    semantic = relation_metadata.get(
        "semantic_slot",
        {}
    )


    decomposition = relation_metadata.get(
        "decomposition",
        {}
    )


    soft = relation_metadata.get(
        "soft_relation",
        {}
    )


    return {

        # ----------------------------------------------------
        # CASE / RETRIEVAL
        # ----------------------------------------------------

        "case_name":
            case_name,

        "aggregate_verdict":
            aggregate_result.get(
                "verdict"
            ),

        "aggregate_stage":
            aggregate_result.get(
                "decision_stage"
            ),

        "rank":
            evidence_row.get(
                "rank"
            ),

        "retrieval_score":
            evidence_row.get(
                "score"
            ),

        "evidence":
            evidence_row.get(
                "evidence"
            ),


        # ----------------------------------------------------
        # LOCAL RESULT
        # ----------------------------------------------------

        "local_verdict":
            result.get(
                "verdict"
            ),

        "local_relation_match":
            result.get(
                "relation_match"
            ),

        "local_decision_stage":
            result.get(
                "decision_stage"
            ),

        "target_value":
            result.get(
                "target_value"
            ),

        "evidence_values":
            result.get(
                "evidence_values"
            ),


        # ----------------------------------------------------
        # B — SEMANTIC SLOT
        # ----------------------------------------------------

        "B_semantic_slot":
            semantic.get(
                "slot_present"
            ),

        "B_slot_span":
            semantic.get(
                "slot_span"
            ),

        "B_valid":
            semantic.get(
                "valid"
            ),

        "B_attempts":
            semantic.get(
                "attempts"
            ),


        # ----------------------------------------------------
        # DETERMINISTIC / CURRENT SLOT
        # ----------------------------------------------------

        "deterministic_candidate":
            relation_metadata.get(
                "deterministic_candidate"
            ),

        "candidate_values":
            relation_metadata.get(
                "candidate_values"
            ),

        "current_slot":
            relation_metadata.get(
                "current_slot"
            ),


        # ----------------------------------------------------
        # RIGID DECOMPOSITION
        # ----------------------------------------------------

        "rigid_target_subject":
            decomposition.get(
                "target_subject"
            ),

        "rigid_target_attribute":
            decomposition.get(
                "target_attribute"
            ),

        "rigid_evidence_subject":
            decomposition.get(
                "evidence_subject"
            ),

        "rigid_evidence_attribute":
            decomposition.get(
                "evidence_attribute"
            ),

        "rigid_same_subject":
            decomposition.get(
                "same_subject"
            ),

        "rigid_same_attribute":
            decomposition.get(
                "same_attribute"
            ),

        "rigid_relation_match":
            decomposition.get(
                "relation_match"
            ),

        "rigid_valid":
            decomposition.get(
                "valid"
            ),

        "rigid_attempts":
            decomposition.get(
                "attempts"
            ),


        # ----------------------------------------------------
        # SOFT RELATION
        # ----------------------------------------------------

        "soft_subject":
            soft.get(
                "subject_compatibility"
            ),

        "soft_attribute":
            soft.get(
                "attribute_compatibility"
            ),

        "soft_subject_reason":
            soft.get(
                "subject_reason"
            ),

        "soft_attribute_reason":
            soft.get(
                "attribute_reason"
            ),

        "soft_relation_match":
            soft.get(
                "relation_match"
            ),

        "soft_valid":
            soft.get(
                "valid"
            ),

        "soft_attempts":
            soft.get(
                "attempts"
            ),


        # ----------------------------------------------------
        # D / RESCUE / E
        # ----------------------------------------------------

        "D_soft_slot":
            relation_metadata.get(
                "D_soft_slot"
            ),

        "rescue_condition":
            relation_metadata.get(
                "rescue_condition"
            ),

        "E_consistency_slot":
            relation_metadata.get(
                "E_consistency_slot"
            ),


        # ----------------------------------------------------
        # DIAGNOSTIC SUMMARY
        # ----------------------------------------------------

        "diagnostic":
            classify_relation_failure(
                relation_metadata
            ),
    }


def trace_verification_result(
    case_name,
    result,
):
    """
    Flatten all Top-k evidence traces from an aggregate
    VerificationResult.
    """

    aggregate = result.to_dict()


    metadata = (
        aggregate.get(
            "metadata"
        )
        or
        {}
    )


    evidence_results = metadata.get(
        "evidence_results",
        []
    )


    rows = []


    for evidence_row in evidence_results:

        rows.append(
            flatten_evidence_result(
                case_name=
                    case_name,

                aggregate_result=
                    aggregate,

                evidence_row=
                    evidence_row,
            )
        )


    return rows
