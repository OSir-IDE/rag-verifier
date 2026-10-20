import gc

import pytest


MIN_FREE_VRAM_GIB = 5.6


@pytest.fixture(scope="session")
def gpu_verifier():

    """
    One CrossEncoder (CPU) + one Qwen (CUDA) shared by every
    `gpu` test in the session, unloaded at the end.

    Only requested by tests marked `gpu`, so a default run
    never loads a model.
    """

    torch = pytest.importorskip("torch")

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for gpu tests.")

    free, _ = torch.cuda.mem_get_info()
    free_gib = free / 1024**3

    if free_gib < MIN_FREE_VRAM_GIB:
        pytest.fail(
            f"Not enough free VRAM: {free_gib:.2f} GiB "
            f"(need {MIN_FREE_VRAM_GIB} GiB)."
        )

    from rag_verifier import (
        CrossEncoderRanker,
        QwenRelationVerifier,
        RAGVerifier,
    )

    ranker = CrossEncoderRanker(device="cpu")
    relation = QwenRelationVerifier()

    yield RAGVerifier(
        relation_verifier=relation,
        evidence_ranker=ranker,
        top_k=3,
    )

    relation.close()

    del relation
    del ranker

    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture
def describe_topk():

    """
    Returns a formatter for the per-evidence Top-k trace, used as
    assertion message.
    """

    return _describe_topk


def _describe_topk(result):

    lines = [
        f"verdict={result.verdict} stage={result.decision_stage}",
    ]

    for row in (result.metadata or {}).get("evidence_results", []):
        lines.append(
            f"  rank={row['rank']} score={row['score']} "
            f"verdict={row['result']['verdict']} "
            f"relation={row['result']['relation_match']} "
            f"| {row['evidence']}"
        )

    return "\n".join(lines)
