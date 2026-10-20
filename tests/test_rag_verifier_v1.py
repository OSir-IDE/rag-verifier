import pytest


pytestmark = pytest.mark.gpu


CASES = [


    # ========================================================
    # 1 — entailment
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
    # 2 — contradiction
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
        id="score-contradiction",
        marks=pytest.mark.xfail(
            strict=True,
            reason=(
                "relation gate scarta l'evidenza di contraddizione "
                "(falso neutral), preesistente a v0.1, vedi audit"
            ),
        ),
    ),


    # ========================================================
    # 3 — same-type wrong owner -> neutral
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
]


@pytest.mark.parametrize(
    "claim, evidence, expected",
    CASES,
)
def test_default_top_k_verdict(
    gpu_verifier,
    describe_topk,
    claim,
    evidence,
    expected,
):

    # Uses the verifier's default top_k, as the original V1
    # smoke test did.
    result = gpu_verifier.verify(
        claim=claim,
        evidence_sentences=evidence,
    )

    assert result.verdict == expected, describe_topk(result)
