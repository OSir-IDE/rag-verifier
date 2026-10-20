import pytest


pytestmark = pytest.mark.gpu


CASES = [


    # ========================================================
    # 1. SUPPORT BELOW WRONG-OWNER DISTRACTOR
    # ========================================================

    pytest.param(
        (
            "The checkpoint-index memory overhead "
            "was exactly 72 KiB per shard."
        ),
        [
            (
                "Optimizer metadata consumed exactly "
                "72 KiB per shard."
            ),
            (
                "Checkpoint-index metadata consumed "
                "exactly 72 KiB per shard."
            ),
            (
                "Checkpoint loading was tested "
                "from local SSD."
            ),
        ],
        "entailment",
        id="kib-entailment",
    ),


    # ========================================================
    # 2. PHASE 4B FAILURE
    #
    # Wrong-slot lexical match can rank above the true
    # contradiction.
    # ========================================================

    pytest.param(
        (
            "The agent completed 7 out of 10 "
            "tool-use tasks correctly."
        ),
        [
            (
                "The benchmark evaluated tool "
                "selection and execution."
            ),
            (
                "The tool-use benchmark score "
                "was 5 out of 10."
            ),
            (
                "7 out of 10 tasks required "
                "browser interaction."
            ),
        ],
        "contradiction",
        id="score-contradiction-below-wrong-slot-top1",
        marks=pytest.mark.xfail(
            strict=True,
            reason=(
                "relation gate scarta l'evidenza di contraddizione "
                "(falso neutral), preesistente a v0.1, vedi audit"
            ),
        ),
    ),


    # ========================================================
    # 3. WRONG OWNER ONLY
    # ========================================================

    pytest.param(
        (
            "The checkpoint-index memory overhead "
            "was exactly 72 KiB per shard."
        ),
        [
            (
                "Optimizer metadata consumed "
                "exactly 72 KiB per shard."
            ),
            (
                "The checkpoint index was stored "
                "separately from tensor payloads."
            ),
            (
                "Checkpoint loading was tested "
                "from local SSD."
            ),
        ],
        "neutral",
        id="wrong-owner-neutral",
    ),


    # ========================================================
    # 4. EXPLICIT CONFLICT
    # ========================================================

    pytest.param(
        (
            "The checkpoint-index memory overhead "
            "was exactly 72 KiB per shard."
        ),
        [
            (
                "Checkpoint-index metadata consumed "
                "exactly 72 KiB per shard."
            ),
            (
                "A second checkpoint-index measurement "
                "reported 56 KiB per shard."
            ),
            (
                "The checkpoint index was stored "
                "separately from tensor payloads."
            ),
        ],
        "conflict",
        id="conflicting-evidence",
    ),
]


@pytest.mark.parametrize(
    "claim, evidence, expected",
    CASES,
)
def test_topk_verdict(
    gpu_verifier,
    describe_topk,
    claim,
    evidence,
    expected,
):

    result = gpu_verifier.verify(
        claim=claim,
        evidence_sentences=evidence,
        top_k=3,
    )

    assert result.verdict == expected, describe_topk(result)
