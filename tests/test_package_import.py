import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

HEAVY_MODULES = (
    "torch",
    "transformers",
    "sentence_transformers",
)


def _modules_loaded_by(code):

    """
    Run `code` in a fresh interpreter and return which heavy
    modules ended up in sys.modules.
    """

    probe = (
        f"{code}\n"
        "import sys\n"
        f"print(','.join(m for m in {HEAVY_MODULES!r} if m in sys.modules))\n"
    )

    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    return [
        name
        for name in completed.stdout.strip().split(",")
        if name
    ]


def test_import_package_does_not_load_heavy_dependencies():

    assert _modules_loaded_by("import rag_verifier") == []


def test_core_symbols_available_without_heavy_dependencies():

    loaded = _modules_loaded_by(
        "from rag_verifier import "
        "RAGVerifier, symbolic_verdict, extract_anchor, "
        "VerificationResult, RelationVerifier, "
        "trace_verification_result"
    )

    assert loaded == []


def test_unknown_attribute_raises_attribute_error():

    import rag_verifier

    with pytest.raises(AttributeError):
        rag_verifier.DoesNotExist


def test_lazy_ranker_resolves_to_class():

    pytest.importorskip("sentence_transformers")

    import rag_verifier
    from rag_verifier.ranker import CrossEncoderRanker

    assert rag_verifier.CrossEncoderRanker is CrossEncoderRanker


def test_lazy_qwen_verifier_resolves_to_class():

    pytest.importorskip("transformers")

    import rag_verifier
    from rag_verifier.qwen_relation import QwenRelationVerifier

    assert rag_verifier.QwenRelationVerifier is QwenRelationVerifier
