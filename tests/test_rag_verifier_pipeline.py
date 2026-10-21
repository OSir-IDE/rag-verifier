import pytest

from rag_verifier import (
    RAGVerifier,
)

from rag_verifier.relation import (
    RelationDecision,
    RelationVerifier,
)


KIB_CLAIM = (
    "The checkpoint-index memory overhead "
    "was exactly 72 KiB per shard."
)

KIB_SUPPORT = (
    "Checkpoint-index metadata consumed "
    "exactly 72 KiB per shard."
)

KIB_CONTRADICTION = (
    "A second checkpoint-index measurement "
    "reported 56 KiB per shard."
)

KIB_WRONG_OWNER = (
    "Optimizer metadata consumed exactly "
    "72 KiB per shard."
)

KIB_NO_VALUE = (
    "The checkpoint index was stored "
    "separately from tensor payloads."
)


# ============================================================
# FAKES
# ============================================================

class FakeRelationVerifier(RelationVerifier):

    """
    Scripted stand-in for QwenRelationVerifier.

    Accepts the relation for every evidence sentence listed in
    `accepted` and records each call.
    """

    def __init__(self, accepted=()):

        self.accepted = set(accepted)
        self.calls = []


    def verify(
        self,
        masked_claim,
        evidence,
        anchor_kind,
    ):

        self.calls.append({
            "masked_claim": masked_claim,
            "evidence": evidence,
            "anchor_kind": anchor_kind,
        })

        match = evidence in self.accepted

        return RelationDecision(
            relation_match=match,
            label="same_relation" if match else "different_relation",
            metadata={"fake": True},
        )


class FakeRanker:

    """
    Ranks evidence by a fixed score table (missing sentences
    score 0), mirroring the CrossEncoderRanker output format.
    """

    def __init__(self, scores):

        self.scores = scores


    def rank(
        self,
        claim,
        evidence_sentences,
    ):

        rows = [
            {
                "evidence": evidence,
                "score": float(self.scores.get(evidence, 0.0)),
            }
            for evidence in evidence_sentences
        ]

        rows.sort(key=lambda row: row["score"], reverse=True)

        for index, row in enumerate(rows, start=1):
            row["rank"] = index

        return rows


class EmptyRanker:

    def rank(self, claim, evidence_sentences):

        return []


# ============================================================
# CONSTRUCTION
# ============================================================

def test_relation_verifier_is_required():

    with pytest.raises(ValueError):
        RAGVerifier(relation_verifier=None)


def test_top_k_must_be_positive_in_constructor():

    with pytest.raises(ValueError):
        RAGVerifier(FakeRelationVerifier(), top_k=0)


def test_top_k_must_be_positive_in_verify():

    verifier = RAGVerifier(FakeRelationVerifier())

    with pytest.raises(ValueError):
        verifier.verify(KIB_CLAIM, [KIB_SUPPORT], top_k=0)


# ============================================================
# AGGREGATE VERDICTS
# ============================================================

def test_entailment_when_only_support_is_decisive():

    relation = FakeRelationVerifier(accepted=[KIB_SUPPORT])
    verifier = RAGVerifier(relation)

    result = verifier.verify(
        KIB_CLAIM,
        [KIB_WRONG_OWNER, KIB_SUPPORT, KIB_NO_VALUE],
    )

    assert result.verdict == "entailment"
    assert result.decision_stage == "topk_entailment"
    assert result.evidence == KIB_SUPPORT
    assert result.target_value == 72.0
    assert result.metadata["aggregation"] == "entailment"
    assert len(result.metadata["supporting_evidence"]) == 1
    assert result.metadata["contradicting_evidence"] == []


def test_contradiction_when_only_contradiction_is_decisive():

    relation = FakeRelationVerifier(accepted=[KIB_CONTRADICTION])
    verifier = RAGVerifier(relation)

    result = verifier.verify(
        KIB_CLAIM,
        [KIB_WRONG_OWNER, KIB_CONTRADICTION, KIB_NO_VALUE],
    )

    assert result.verdict == "contradiction"
    assert result.decision_stage == "topk_contradiction"
    assert result.evidence == KIB_CONTRADICTION
    assert result.evidence_values == [56.0]
    assert len(result.metadata["contradicting_evidence"]) == 1


def test_neutral_when_relation_rejects_everything():

    relation = FakeRelationVerifier(accepted=[])
    verifier = RAGVerifier(relation)

    result = verifier.verify(
        KIB_CLAIM,
        [KIB_WRONG_OWNER, KIB_SUPPORT, KIB_NO_VALUE],
    )

    assert result.verdict == "neutral"
    assert result.decision_stage == "topk_no_decisive_evidence"
    assert result.relation_match is False
    assert [
        row["result"]["decision_stage"]
        for row in result.metadata["evidence_results"]
    ] == ["relation_abstain"] * 3


def test_conflict_when_support_and_contradiction_are_decisive():

    relation = FakeRelationVerifier(
        accepted=[KIB_SUPPORT, KIB_CONTRADICTION],
    )
    ranker = FakeRanker({
        KIB_CONTRADICTION: 0.9,
        KIB_SUPPORT: 0.5,
        KIB_NO_VALUE: 0.1,
    })
    verifier = RAGVerifier(relation, evidence_ranker=ranker)

    result = verifier.verify(
        KIB_CLAIM,
        [KIB_SUPPORT, KIB_CONTRADICTION, KIB_NO_VALUE],
    )

    assert result.verdict == "conflict"
    assert result.decision_stage == "topk_conflict"
    # The best-ranked decisive evidence is the primary one.
    assert result.evidence == KIB_CONTRADICTION
    assert result.retrieval_score == 0.9
    assert [
        row["evidence"] for row in result.metadata["supporting_evidence"]
    ] == [KIB_SUPPORT]
    assert [
        row["evidence"] for row in result.metadata["contradicting_evidence"]
    ] == [KIB_CONTRADICTION]


def test_neutral_rows_do_not_block_a_decisive_verdict():

    relation = FakeRelationVerifier(accepted=[KIB_SUPPORT, KIB_NO_VALUE])
    verifier = RAGVerifier(relation)

    result = verifier.verify(
        KIB_CLAIM,
        [KIB_NO_VALUE, KIB_SUPPORT],
    )

    assert result.verdict == "entailment"
    assert result.metadata["evidence_results"][0]["result"][
        "decision_stage"
    ] == "relation_match_but_no_value"


# ============================================================
# EARLY EXITS
# ============================================================

def test_no_evidence_is_neutral_without_relation_calls():

    relation = FakeRelationVerifier()
    verifier = RAGVerifier(relation)

    result = verifier.verify(KIB_CLAIM, [])

    assert result.verdict == "neutral"
    assert result.decision_stage == "no_evidence"
    assert relation.calls == []


def test_empty_ranking_is_neutral():

    relation = FakeRelationVerifier()
    verifier = RAGVerifier(relation, evidence_ranker=EmptyRanker())

    result = verifier.verify(KIB_CLAIM, [KIB_SUPPORT])

    assert result.verdict == "neutral"
    assert result.decision_stage == "no_ranked_evidence"
    assert relation.calls == []


def test_claim_without_anchor_never_calls_relation_verifier():

    relation = FakeRelationVerifier(accepted=[KIB_SUPPORT])
    verifier = RAGVerifier(relation)

    result = verifier.verify(
        "The model was trained on a large corpus.",
        [KIB_SUPPORT, KIB_NO_VALUE],
    )

    assert result.verdict == "neutral"
    assert relation.calls == []
    assert [
        row["result"]["decision_stage"]
        for row in result.metadata["evidence_results"]
    ] == ["unsupported_anchor_type"] * 2


# ============================================================
# RELATION VERIFIER INPUT
# ============================================================

def test_relation_verifier_receives_masked_claim_and_anchor_kind():

    relation = FakeRelationVerifier(accepted=[KIB_SUPPORT])
    verifier = RAGVerifier(relation)

    result = verifier.verify(KIB_CLAIM, [KIB_SUPPORT])

    assert relation.calls == [{
        "masked_claim": (
            "The checkpoint-index memory overhead "
            "was exactly <ANCHOR> per shard."
        ),
        "evidence": KIB_SUPPORT,
        "anchor_kind": "kib",
    }]
    assert result.metadata["relation_label"] == "same_relation"
    assert result.metadata["relation_metadata"] == {"fake": True}


def test_irregular_whitespace_in_anchor_does_not_crash_verify():

    relation = FakeRelationVerifier(accepted=[KIB_SUPPORT])
    verifier = RAGVerifier(relation)

    result = verifier.verify(
        "The checkpoint-index memory overhead was exactly 72  KiB per shard.",
        [KIB_SUPPORT],
    )

    assert result.verdict == "entailment"
    assert relation.calls[0]["masked_claim"] == (
        "The checkpoint-index memory overhead "
        "was exactly <ANCHOR> per shard."
    )


def test_token_count_with_suffix_is_verified_end_to_end():

    support = "Pretraining used 50B tokens."
    contradiction = "Pretraining used 100B tokens."

    relation = FakeRelationVerifier(accepted=[support, contradiction])
    verifier = RAGVerifier(relation)

    assert verifier.verify("Pretraining used 50B tokens.", [support]).verdict == "entailment"
    assert verifier.verify("Pretraining used 50B tokens.", [contradiction]).verdict == "contradiction"
    assert relation.calls[0]["masked_claim"] == "Pretraining used <ANCHOR>."


# ============================================================
# RANKING AND TOP-K
# ============================================================

def test_without_ranker_input_order_is_kept_and_score_is_none():

    relation = FakeRelationVerifier()
    verifier = RAGVerifier(relation, top_k=3)

    result = verifier.verify(
        KIB_CLAIM,
        [KIB_NO_VALUE, KIB_SUPPORT],
    )

    assert [row["evidence"] for row in result.metadata["ranking"]] == [
        KIB_NO_VALUE,
        KIB_SUPPORT,
    ]
    assert all(
        row["score"] is None for row in result.metadata["ranking"]
    )


def test_only_top_k_ranked_evidence_is_verified():

    relation = FakeRelationVerifier(
        accepted=[KIB_SUPPORT, KIB_CONTRADICTION],
    )
    ranker = FakeRanker({
        KIB_CONTRADICTION: 0.9,
        KIB_WRONG_OWNER: 0.8,
        KIB_SUPPORT: 0.1,
    })
    verifier = RAGVerifier(relation, evidence_ranker=ranker, top_k=2)

    result = verifier.verify(
        KIB_CLAIM,
        [KIB_SUPPORT, KIB_WRONG_OWNER, KIB_CONTRADICTION],
    )

    # The support ranks third, so it is never verified and
    # the verdict is contradiction rather than conflict.
    assert [call["evidence"] for call in relation.calls] == [
        KIB_CONTRADICTION,
        KIB_WRONG_OWNER,
    ]
    assert result.verdict == "contradiction"
    assert result.metadata["top_k"] == 2


def test_verify_top_k_overrides_constructor_default():

    relation = FakeRelationVerifier(accepted=[KIB_SUPPORT])
    verifier = RAGVerifier(relation, top_k=3)

    verifier.verify(
        KIB_CLAIM,
        [KIB_SUPPORT, KIB_NO_VALUE, KIB_WRONG_OWNER],
        top_k=1,
    )

    assert len(relation.calls) == 1
