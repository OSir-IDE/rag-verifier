"""
Arm A2, "Qwen direct" (PREREGISTRATION_EVAL.md §5): the prompt, its
construction from the top-3 ranked evidence, and the label extraction
rule. No model is loaded here.

Extraction rule: the first occurrence of "LABEL:" followed by one of
the four labels (case-insensitive, optional spaces after the colon,
the label must be a whole word) gives the label; anything else is
"unparseable", which the analysis counts as an error (§5).
"""

import re


LABELS = ("entailment", "contradiction", "conflict", "neutral")

UNPARSEABLE = "unparseable"

N_EVIDENCE = 3

# Text provided by Orfeo; frozen with the code (§7.1). Revision 1/3
# (2026-10-21): label definitions rewritten, conflict first, because
# conflict was never predicted on the pilot (0/18).
DIRECT_PROMPT = """\
You will be given a claim and up to three evidence sentences. Decide how the evidence relates to the claim.

Labels:
- conflict: the evidence contains both a sentence that supports the claim and a sentence that contradicts it, for example two sentences about the same subject and attribute that give different values, one of them matching the claim. Check every evidence sentence before answering; if both kinds are present, the answer is conflict, even when one sentence matches the claim exactly.
- entailment: at least one evidence sentence states the same thing as the claim, including its specific values, and no evidence sentence contradicts it.
- contradiction: at least one evidence sentence is about the same subject and the same attribute as the claim but gives a different value or the opposite status, and no evidence sentence supports the claim.
- neutral: no evidence sentence is about the same subject and attribute as the claim, so the claim can be neither supported nor contradicted.

Claim: {claim}

Evidence:
[1] {evidence_1}
[2] {evidence_2}
[3] {evidence_3}

Answer with exactly one line in this format:
LABEL: <entailment|contradiction|conflict|neutral>"""

_LABEL = re.compile(
    r"LABEL:\s*(" + "|".join(LABELS) + r")\b",
    re.IGNORECASE,
)


def build_prompt(claim, ranked_evidence):

    """
    Fill the prompt with the claim and the first three evidence
    sentences in ranker order (rank 1 first).
    """

    ranked_evidence = list(ranked_evidence)

    if len(ranked_evidence) < N_EVIDENCE:
        raise ValueError(
            f"the direct prompt needs {N_EVIDENCE} ranked evidence sentences, got {len(ranked_evidence)}"
        )

    first, second, third = ranked_evidence[:N_EVIDENCE]

    return DIRECT_PROMPT.format(
        claim=claim,
        evidence_1=first,
        evidence_2=second,
        evidence_3=third,
    )


def extract_label(output):

    """
    The label of the first "LABEL: <label>" in `output`, lowercased,
    or "unparseable".
    """

    match = _LABEL.search(output or "")

    return match.group(1).lower() if match else UNPARSEABLE
