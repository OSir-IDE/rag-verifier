from .models import (
    VerificationResult,
)

from .parsing import (
    extract_anchor,
    mask_anchor,
    comparable_values,
)

from .symbolic import (
    symbolic_verdict,
)

from .relation import (
    RelationDecision,
    RelationVerifier,
)

from .ranker import (
    CrossEncoderRanker,
)

from .qwen_relation import (
    QwenRelationVerifier,
)

from .pipeline import (
    RAGVerifier,
)


__all__ = [
    "VerificationResult",

    "extract_anchor",
    "mask_anchor",
    "comparable_values",

    "symbolic_verdict",

    "RelationDecision",
    "RelationVerifier",

    "CrossEncoderRanker",
    "QwenRelationVerifier",

    "RAGVerifier",
]


__version__ = "0.4.0"


from .diagnostics import (
    classify_relation_failure,
    flatten_evidence_result,
    trace_verification_result,
)
