import gc

import torch

from rag_verifier import (
    CrossEncoderRanker,
    QwenRelationVerifier,
    RAGVerifier,
)


# ============================================================
# GPU GUARD
# ============================================================

if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA required."
    )


free, total = (
    torch.cuda.mem_get_info()
)


free_gib = (
    free
    /
    1024**3
)


print()
print("=" * 100)
print("RAG VERIFIER V1.1 — TOP-K SMOKE TEST")
print("=" * 100)


print(
    "Free VRAM:",
    f"{free_gib:.2f} GiB",
)


if free_gib < 5.6:

    raise RuntimeError(
        "Not enough free VRAM.\n"
        "Restart kernel and run:\n\n"
        "%run test_rag_verifier_topk.py"
    )


# ============================================================
# COMPONENTS
# ============================================================

print()
print(
    "Loading CrossEncoder..."
)


ranker = CrossEncoderRanker(
    device="cpu"
)


print(
    "Loading Qwen..."
)


relation = (
    QwenRelationVerifier()
)


verifier = RAGVerifier(
    relation_verifier=
        relation,

    evidence_ranker=
        ranker,

    top_k=3,
)


# ============================================================
# TEST CASES
# ============================================================

CASES = [


    # ========================================================
    # 1. SUPPORT BELOW WRONG-OWNER DISTRACTOR
    # ========================================================

    {
        "name":
            "KiB entailment",

        "claim":
            (
                "The checkpoint-index memory overhead "
                "was exactly 72 KiB per shard."
            ),

        "evidence":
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

        "expected":
            "entailment",
    },


    # ========================================================
    # 2. PHASE 4B FAILURE
    #
    # Wrong-slot lexical match can rank above the true
    # contradiction.
    # ========================================================

    {
        "name":
            "score contradiction below wrong-slot Top1",

        "claim":
            (
                "The agent completed 7 out of 10 "
                "tool-use tasks correctly."
            ),

        "evidence":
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

        "expected":
            "contradiction",
    },


    # ========================================================
    # 3. WRONG OWNER ONLY
    # ========================================================

    {
        "name":
            "wrong-owner neutral",

        "claim":
            (
                "The checkpoint-index memory overhead "
                "was exactly 72 KiB per shard."
            ),

        "evidence":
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

        "expected":
            "neutral",
    },


    # ========================================================
    # 4. EXPLICIT CONFLICT
    # ========================================================

    {
        "name":
            "conflicting evidence",

        "claim":
            (
                "The checkpoint-index memory overhead "
                "was exactly 72 KiB per shard."
            ),

        "evidence":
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

        "expected":
            "conflict",
    },
]


# ============================================================
# RUN
# ============================================================

passed = 0


for index, case in enumerate(
    CASES,
    start=1,
):

    print()
    print("-" * 100)

    print(
        f"CASE {index}: "
        f"{case['name']}"
    )

    print("-" * 100)


    result = verifier.verify(
        claim=
            case[
                "claim"
            ],

        evidence_sentences=
            case[
                "evidence"
            ],

        top_k=3,
    )


    print(
        "Expected:",
        case[
            "expected"
        ]
    )


    print(
        "Verdict:",
        result.verdict
    )


    print(
        "Primary evidence:",
        result.evidence
    )


    print(
        "Decision stage:",
        result.decision_stage
    )


    print(
        "Target value:",
        result.target_value
    )


    print(
        "Primary evidence values:",
        result.evidence_values
    )


    print(
        "Retrieval score:",
        result.retrieval_score
    )


    metadata = (
        result.metadata
        or
        {}
    )


    evidence_results = (
        metadata.get(
            "evidence_results",
            [],
        )
    )


    print()
    print(
        "TOP-K VERIFICATION:"
    )


    for row in evidence_results:

        sub_result = (
            row[
                "result"
            ]
        )


        print(
            f"  rank={row['rank']} "
            f"score={row['score']} "
            f"verdict={sub_result['verdict']} "
            f"relation={sub_result['relation_match']}"
        )


        print(
            "   ",
            row[
                "evidence"
            ],
        )


    supporting = (
        metadata.get(
            "supporting_evidence",
            [],
        )
    )


    contradicting = (
        metadata.get(
            "contradicting_evidence",
            [],
        )
    )


    print()
    print(
        "Supporting evidence:",
        len(
            supporting
        )
    )


    print(
        "Contradicting evidence:",
        len(
            contradicting
        )
    )


    ok = (
        result.verdict
        ==
        case[
            "expected"
        ]
    )


    print()
    print(
        "RESULT:",
        "PASS" if ok else "FAIL"
    )


    if ok:

        passed += 1


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 100)
print("SUMMARY")
print("=" * 100)


print(
    f"Passed: "
    f"{passed}/{len(CASES)}"
)


# ============================================================
# CLEANUP
# ============================================================

relation.close()

del verifier
del relation
del ranker

gc.collect()

torch.cuda.empty_cache()


print()
print(
    "Qwen unloaded."
)


if passed == len(
    CASES
):

    print()
    print(
        "All Phase 4C tests passed."
    )


else:

    print()
    print(
        "One or more tests failed."
    )

    print(
        "Do NOT modify prompts yet; "
        "inspect ranking and per-evidence verdicts first."
    )
