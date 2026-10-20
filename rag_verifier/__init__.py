import importlib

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


# Single source of the package version (read by pyproject.toml).
__version__ = "0.2.0"


from .diagnostics import (
    classify_relation_failure,
    flatten_evidence_result,
    trace_verification_result,
)


# ============================================================
# LAZY BACKENDS
#
# The model backends pull in torch / transformers /
# sentence_transformers. They are imported on first access
# so that `import rag_verifier` stays lightweight.
# ============================================================

_LAZY_ATTRIBUTES = {
    "CrossEncoderRanker":
        ".ranker",

    "QwenRelationVerifier":
        ".qwen_relation",
}


def __getattr__(name):

    if name not in _LAZY_ATTRIBUTES:

        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        )


    module = importlib.import_module(
        _LAZY_ATTRIBUTES[
            name
        ],
        __name__,
    )


    value = getattr(
        module,
        name,
    )


    globals()[
        name
    ] = value


    return value
