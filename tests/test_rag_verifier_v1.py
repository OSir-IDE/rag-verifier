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
        "CUDA is required for this test."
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
print("=" * 90)
print("RAG VERIFIER V1 — END-TO-END SMOKE TEST")
print("=" * 90)


print(
    "Free VRAM:",
    f"{free_gib:.2f} GiB",
)


if free_gib < 5.6:

    raise RuntimeError(
        "Not enough free VRAM.\n"
        "Restart the kernel and rerun Phase 4B."
    )


# ============================================================
# LOAD COMPONENTS
# ============================================================

print()
print("Loading CrossEncoder ranker...")


ranker = CrossEncoderRanker(
    device="cpu"
)


print(
    "CrossEncoder loaded."
)


print()
print("Loading Qwen relation verifier...")


relation = (
    QwenRelationVerifier()
)


print(
    "Qwen relation verifier loaded."
)


verifier = RAGVerifier(
    relation_verifier=
        relation,

    evidence_ranker=
        ranker,
)


# ============================================================
# CONTROLLED TEST CASES
# ============================================================

CASES = [


    # ========================================================
    # 1 — entailment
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
    # 2 — contradiction
    # ========================================================

    {
        "name":
            "score contradiction",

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
    # 3 — same-type wrong owner -> neutral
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
    print("-" * 90)
    print(
        f"CASE {index}: "
        f"{case['name']}"
    )
    print("-" * 90)


    result = verifier.verify(
        claim=
            case[
                "claim"
            ],

        evidence_sentences=
            case[
                "evidence"
            ],
    )


    result_dict = (
        result.to_dict()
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
        "Evidence:",
        result.evidence
    )


    print(
        "Retrieval score:",
        result.retrieval_score
    )


    print(
        "Relation match:",
        result.relation_match
    )


    print(
        "Target value:",
        result.target_value
    )


    print(
        "Evidence values:",
        result.evidence_values
    )


    print(
        "Decision stage:",
        result.decision_stage
    )


    relation_metadata = (
        result.metadata[
            "relation_metadata"
        ]
    )


    print(
        "Semantic slot:",
        relation_metadata[
            "semantic_slot"
        ][
            "slot_present"
        ]
    )


    print(
        "D soft slot:",
        relation_metadata[
            "D_soft_slot"
        ]
    )


    print(
        "Consistency rescue:",
        relation_metadata[
            "rescue_condition"
        ]
    )


    ok = (
        result.verdict
        ==
        case[
            "expected"
        ]
    )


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
print("=" * 90)
print("SUMMARY")
print("=" * 90)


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


if passed != len(
    CASES
):

    print()
    print(
        "NOTE:"
    )

    print(
        "A smoke-test failure is scientifically useful. "
        "Do NOT modify prompts yet."
    )


else:

    print()
    print(
        "All Phase 4B smoke tests passed."
    )
