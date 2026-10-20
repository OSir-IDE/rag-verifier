from .models import VerificationResult

from .parsing import (
    extract_anchor,
    mask_anchor,
)

from .symbolic import (
    symbolic_verdict,
)


class RAGVerifier:

    """
    Reusable factual verification pipeline.

    V1.1 architecture:

        claim
          |
          v
        evidence ranking
          |
          v
        verify Top-k evidence units independently
          |
          v
        conflict-aware aggregation


    Aggregate verdicts:

        entailment only
            -> entailment

        contradiction only
            -> contradiction

        no decisive evidence
            -> neutral

        entailment + contradiction
            -> conflict


    The CrossEncoder is therefore used as a RANKER,
    not as a final factual decision-maker.
    """


    def __init__(
        self,
        relation_verifier,
        evidence_ranker=None,
        top_k=3,
    ):

        if relation_verifier is None:

            raise ValueError(
                "relation_verifier is required."
            )


        if top_k < 1:

            raise ValueError(
                "top_k must be >= 1."
            )


        self.relation_verifier = (
            relation_verifier
        )


        self.evidence_ranker = (
            evidence_ranker
        )


        self.top_k = int(
            top_k
        )


    # ========================================================
    # VERIFY ONE EVIDENCE UNIT
    # ========================================================

    def verify_evidence(
        self,
        claim,
        evidence,
    ):

        signature = extract_anchor(
            claim
        )


        if signature is None:

            return VerificationResult(
                claim=claim,

                verdict="neutral",

                evidence=evidence,

                relation_match=None,

                anchor_kind=None,

                decision_stage=
                    "unsupported_anchor_type",
            )


        masked_claim = mask_anchor(
            claim,
            signature,
        )


        relation = (
            self.relation_verifier
            .verify(
                masked_claim=
                    masked_claim,

                evidence=
                    evidence,

                anchor_kind=
                    signature[
                        "kind"
                    ],
            )
        )


        symbolic = symbolic_verdict(
            claim=claim,

            evidence=evidence,

            relation_match=
                relation.relation_match,
        )


        return VerificationResult(
            claim=
                claim,

            verdict=
                symbolic[
                    "verdict"
                ],

            evidence=
                evidence,

            relation_match=
                relation.relation_match,

            target_value=
                symbolic[
                    "target_value"
                ],

            evidence_values=
                symbolic[
                    "evidence_values"
                ],

            anchor_kind=
                symbolic[
                    "anchor_kind"
                ],

            decision_stage=
                symbolic[
                    "decision_stage"
                ],

            confidence=
                relation.confidence,

            metadata={
                "masked_claim":
                    masked_claim,

                "relation_label":
                    relation.label,

                "relation_metadata":
                    relation.metadata,
            },
        )


    # ========================================================
    # RANK EVIDENCE
    # ========================================================

    def rank_evidence(
        self,
        claim,
        evidence_sentences,
    ):

        evidence_sentences = list(
            evidence_sentences
        )


        if not evidence_sentences:

            return []


        if self.evidence_ranker is None:

            return [
                {
                    "rank":
                        index,

                    "evidence":
                        evidence,

                    "score":
                        None,
                }

                for index, evidence
                in enumerate(
                    evidence_sentences,
                    start=1,
                )
            ]


        return (
            self.evidence_ranker
            .rank(
                claim=
                    claim,

                evidence_sentences=
                    evidence_sentences,
            )
        )


    # ========================================================
    # AGGREGATE VERIFIED EVIDENCE
    # ========================================================

    def _aggregate(
        self,
        claim,
        ranking,
        verified_rows,
    ):

        supports = [
            row

            for row
            in verified_rows

            if (
                row[
                    "result"
                ].verdict
                ==
                "entailment"
            )
        ]


        contradictions = [
            row

            for row
            in verified_rows

            if (
                row[
                    "result"
                ].verdict
                ==
                "contradiction"
            )
        ]


        # ----------------------------------------------------
        # Conflict
        # ----------------------------------------------------

        if (
            supports
            and
            contradictions
        ):

            decisive = sorted(
                (
                    supports
                    +
                    contradictions
                ),

                key=lambda row:
                    row[
                        "rank"
                    ],
            )


            primary = decisive[
                0
            ]


            return VerificationResult(
                claim=
                    claim,

                verdict=
                    "conflict",

                evidence=
                    primary[
                        "evidence"
                    ],

                relation_match=
                    True,

                target_value=
                    primary[
                        "result"
                    ].target_value,

                evidence_values=
                    primary[
                        "result"
                    ].evidence_values,

                anchor_kind=
                    primary[
                        "result"
                    ].anchor_kind,

                decision_stage=
                    "topk_conflict",

                retrieval_score=
                    primary[
                        "score"
                    ],

                confidence=None,

                metadata={
                    "aggregation":
                        "conflict",

                    "top_k":
                        len(
                            verified_rows
                        ),

                    "supporting_evidence":
                        [
                            {
                                "rank":
                                    row[
                                        "rank"
                                    ],

                                "score":
                                    row[
                                        "score"
                                    ],

                                "evidence":
                                    row[
                                        "evidence"
                                    ],
                            }

                            for row
                            in supports
                        ],

                    "contradicting_evidence":
                        [
                            {
                                "rank":
                                    row[
                                        "rank"
                                    ],

                                "score":
                                    row[
                                        "score"
                                    ],

                                "evidence":
                                    row[
                                        "evidence"
                                    ],
                            }

                            for row
                            in contradictions
                        ],

                    "evidence_results":
                        [
                            {
                                "rank":
                                    row[
                                        "rank"
                                    ],

                                "score":
                                    row[
                                        "score"
                                    ],

                                "evidence":
                                    row[
                                        "evidence"
                                    ],

                                "result":
                                    row[
                                        "result"
                                    ].to_dict(),
                            }

                            for row
                            in verified_rows
                        ],

                    "ranking":
                        ranking,
                },
            )


        # ----------------------------------------------------
        # Entailment
        # ----------------------------------------------------

        if supports:

            primary = sorted(
                supports,

                key=lambda row:
                    row[
                        "rank"
                    ],
            )[0]


            result = (
                primary[
                    "result"
                ]
            )


            result.retrieval_score = (
                primary[
                    "score"
                ]
            )


            result.decision_stage = (
                "topk_entailment"
            )


            if result.metadata is None:

                result.metadata = {}


            result.metadata.update({
                "aggregation":
                    "entailment",

                "top_k":
                    len(
                        verified_rows
                    ),

                "supporting_evidence":
                    [
                        {
                            "rank":
                                row[
                                    "rank"
                                ],

                            "score":
                                row[
                                    "score"
                                ],

                            "evidence":
                                row[
                                    "evidence"
                                ],
                        }

                        for row
                        in supports
                    ],

                "contradicting_evidence":
                    [],

                "evidence_results":
                    [
                        {
                            "rank":
                                row[
                                    "rank"
                                ],

                            "score":
                                row[
                                    "score"
                                ],

                            "evidence":
                                row[
                                    "evidence"
                                ],

                            "result":
                                row[
                                    "result"
                                ].to_dict(),
                        }

                        for row
                        in verified_rows
                    ],

                "ranking":
                    ranking,
            })


            return result


        # ----------------------------------------------------
        # Contradiction
        # ----------------------------------------------------

        if contradictions:

            primary = sorted(
                contradictions,

                key=lambda row:
                    row[
                        "rank"
                    ],
            )[0]


            result = (
                primary[
                    "result"
                ]
            )


            result.retrieval_score = (
                primary[
                    "score"
                ]
            )


            result.decision_stage = (
                "topk_contradiction"
            )


            if result.metadata is None:

                result.metadata = {}


            result.metadata.update({
                "aggregation":
                    "contradiction",

                "top_k":
                    len(
                        verified_rows
                    ),

                "supporting_evidence":
                    [],

                "contradicting_evidence":
                    [
                        {
                            "rank":
                                row[
                                    "rank"
                                ],

                            "score":
                                row[
                                    "score"
                                ],

                            "evidence":
                                row[
                                    "evidence"
                                ],
                        }

                        for row
                        in contradictions
                    ],

                "evidence_results":
                    [
                        {
                            "rank":
                                row[
                                    "rank"
                                ],

                            "score":
                                row[
                                    "score"
                                ],

                            "evidence":
                                row[
                                    "evidence"
                                ],

                            "result":
                                row[
                                    "result"
                                ].to_dict(),
                        }

                        for row
                        in verified_rows
                    ],

                "ranking":
                    ranking,
            })


            return result


        # ----------------------------------------------------
        # Neutral
        # ----------------------------------------------------

        if verified_rows:

            primary = verified_rows[
                0
            ]


            first_result = (
                primary[
                    "result"
                ]
            )


            return VerificationResult(
                claim=
                    claim,

                verdict=
                    "neutral",

                evidence=
                    primary[
                        "evidence"
                    ],

                relation_match=
                    False,

                target_value=
                    first_result
                    .target_value,

                evidence_values=
                    first_result
                    .evidence_values,

                anchor_kind=
                    first_result
                    .anchor_kind,

                decision_stage=
                    "topk_no_decisive_evidence",

                retrieval_score=
                    primary[
                        "score"
                    ],

                confidence=None,

                metadata={
                    "aggregation":
                        "neutral",

                    "top_k":
                        len(
                            verified_rows
                        ),

                    "supporting_evidence":
                        [],

                    "contradicting_evidence":
                        [],

                    "evidence_results":
                        [
                            {
                                "rank":
                                    row[
                                        "rank"
                                    ],

                                "score":
                                    row[
                                        "score"
                                    ],

                                "evidence":
                                    row[
                                        "evidence"
                                    ],

                                "result":
                                    row[
                                        "result"
                                    ].to_dict(),
                            }

                            for row
                            in verified_rows
                        ],

                    "ranking":
                        ranking,
                },
            )


        return VerificationResult(
            claim=claim,

            verdict="neutral",

            evidence=None,

            relation_match=None,

            decision_stage=
                "no_verified_evidence",

            metadata={
                "ranking":
                    ranking,
            },
        )


    # ========================================================
    # PUBLIC VERIFY
    # ========================================================

    def verify(
        self,
        claim,
        evidence_sentences,
        top_k=None,
    ):

        evidence_sentences = list(
            evidence_sentences
        )


        if not evidence_sentences:

            return VerificationResult(
                claim=claim,

                verdict="neutral",

                evidence=None,

                relation_match=None,

                decision_stage=
                    "no_evidence",
            )


        ranking = self.rank_evidence(
            claim=
                claim,

            evidence_sentences=
                evidence_sentences,
        )


        if not ranking:

            return VerificationResult(
                claim=claim,

                verdict="neutral",

                evidence=None,

                relation_match=None,

                decision_stage=
                    "no_ranked_evidence",
            )


        k = (
            self.top_k

            if top_k is None

            else int(
                top_k
            )
        )


        if k < 1:

            raise ValueError(
                "top_k must be >= 1."
            )


        selected = ranking[
            :min(
                k,
                len(
                    ranking
                ),
            )
        ]


        verified_rows = []


        for ranked in selected:

            result = self.verify_evidence(
                claim=
                    claim,

                evidence=
                    ranked[
                        "evidence"
                    ],
            )


            verified_rows.append({
                "rank":
                    ranked[
                        "rank"
                    ],

                "score":
                    ranked[
                        "score"
                    ],

                "evidence":
                    ranked[
                        "evidence"
                    ],

                "result":
                    result,
            })


        return self._aggregate(
            claim=
                claim,

            ranking=
                ranking,

            verified_rows=
                verified_rows,
        )
