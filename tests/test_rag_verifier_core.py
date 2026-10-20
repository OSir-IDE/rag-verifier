from rag_verifier.parsing import (
    extract_anchor,
    mask_anchor,
    comparable_values,
)

from rag_verifier.symbolic import (
    symbolic_verdict,
)


CASES = [


    # ========================================================
    # KiB entailment
    # ========================================================

    {
        "claim":
            (
                "The checkpoint-index memory overhead "
                "was exactly 72 KiB per shard."
            ),

        "evidence":
            (
                "Checkpoint-index metadata consumed "
                "exactly 72 KiB per shard."
            ),

        "relation_match":
            True,

        "expected":
            "entailment",
    },


    # ========================================================
    # KiB contradiction
    # ========================================================

    {
        "claim":
            (
                "The checkpoint-index memory overhead "
                "was exactly 72 KiB per shard."
            ),

        "evidence":
            (
                "Checkpoint-index metadata consumed "
                "56 KiB per shard."
            ),

        "relation_match":
            True,

        "expected":
            "contradiction",
    },


    # ========================================================
    # same-type wrong owner
    # ========================================================

    {
        "claim":
            (
                "The checkpoint-index memory overhead "
                "was exactly 72 KiB per shard."
            ),

        "evidence":
            (
                "Optimizer metadata consumed exactly "
                "72 KiB per shard."
            ),

        "relation_match":
            False,

        "expected":
            "neutral",
    },


    # ========================================================
    # score contradiction
    # ========================================================

    {
        "claim":
            (
                "The agent completed 7 out of 10 "
                "tool-use tasks correctly."
            ),

        "evidence":
            (
                "The tool-use benchmark score "
                "was 5 out of 10."
            ),

        "relation_match":
            True,

        "expected":
            "contradiction",
    },


    # ========================================================
    # range entailment
    # ========================================================

    {
        "claim":
            (
                "The recommended speculative-prefetch "
                "window was roughly 2k to 5k tokens."
            ),

        "evidence":
            (
                "The practical speculative-prefetch window "
                "was approximately 2k to 5k tokens."
            ),

        "relation_match":
            True,

        "expected":
            "entailment",
    },


    # ========================================================
    # polarity contradiction
    # ========================================================

    {
        "claim":
            (
                "The fused CUDA graph-capture path "
                "was not usable in the tested runtime."
            ),

        "evidence":
            (
                "The fused CUDA graph-capture path "
                "was usable in the tested runtime."
            ),

        "relation_match":
            True,

        "expected":
            "contradiction",
    },


    # ========================================================
    # token contradiction
    # ========================================================

    {
        "claim":
            (
                "The first strong streaming "
                "backpressure point occurred "
                "at 6,144 tokens."
            ),

        "evidence":
            (
                "The first major streaming "
                "backpressure event began "
                "at 8,192 tokens."
            ),

        "relation_match":
            True,

        "expected":
            "contradiction",
    },
]


print()
print("=" * 90)
print("RAG VERIFIER V1 — DETERMINISTIC CORE TEST")
print("=" * 90)


passed = 0


for index, case in enumerate(
    CASES,
    start=1,
):

    result = symbolic_verdict(
        claim=
            case[
                "claim"
            ],

        evidence=
            case[
                "evidence"
            ],

        relation_match=
            case[
                "relation_match"
            ],
    )


    ok = (
        result[
            "verdict"
        ]
        ==
        case[
            "expected"
        ]
    )


    print()
    print(
        f"Case {index}:",
        "PASS" if ok else "FAIL"
    )


    print(
        "Expected:",
        case[
            "expected"
        ]
    )


    print(
        "Got:",
        result[
            "verdict"
        ]
    )


    print(
        "Anchor:",
        result[
            "anchor_kind"
        ]
    )


    print(
        "Target:",
        result[
            "target_value"
        ]
    )


    print(
        "Evidence:",
        result[
            "evidence_values"
        ]
    )


    if ok:

        passed += 1


print()
print(
    f"Passed: {passed}/{len(CASES)}"
)


assert passed == len(
    CASES
)


# ============================================================
# masking smoke test
# ============================================================

claim = (
    "The checkpoint-index memory overhead "
    "was exactly 72 KiB per shard."
)


signature = extract_anchor(
    claim
)


masked = mask_anchor(
    claim,
    signature,
)


print()
print(
    "Masking test:"
)


print(
    masked
)


assert (
    "<ANCHOR>"
    in
    masked
)


print()
print(
    "All deterministic-core tests passed."
)
