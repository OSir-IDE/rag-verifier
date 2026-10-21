import gc
import hashlib
import json

import pytest


MIN_FREE_VRAM_GIB = 5.6


# ============================================================
# SYNTHETIC DEVELOPMENT DOCUMENTS (evalgen tests)
# ============================================================

EVALGEN_SUBJECTS = [
    "The cache index", "The optimizer state", "The tokenizer table",
    "The router buffer", "The embedding store", "The scheduler queue",
]


def evalgen_document_text(doc_number):

    """
    A synthetic development document with every kind of candidate
    plus plain sentences. Values vary with the document number.
    """

    lines = []

    for i, subject in enumerate(EVALGEN_SUBJECTS):
        n = doc_number * 10 + i + 1
        lines += [
            f"{subject} used {n} KiB per shard.",
            f"{subject} handled {n * 128:,} tokens.",
            f"{subject} scored {i + 2}/10 on the suite.",
            f"{subject} was tuned to {i + 1}k to {i + 4}k.",
            f"{subject} needed {n} GB.",
            f"{subject} took {n} ms.",
            f"{subject} was usable." if i % 2 else f"{subject} failed.",
            f"{subject} was rewritten for clarity.",
            f"{subject} is documented in the guide.",
        ]

    return "\n".join(f"- {line}" for line in lines) + "\n"


@pytest.fixture
def docs_folder(tmp_path):

    """
    Six synthetic documents with a valid documents.json.
    """

    folder = tmp_path / "docs"
    folder.mkdir()
    entries = []

    for number in range(6):
        data = evalgen_document_text(number).encode("utf-8")
        (folder / f"doc{number}.txt").write_bytes(data)
        entries.append({
            "doc_id": f"doc{number}",
            "file": f"doc{number}.txt",
            "url": f"https://example.org/doc{number}",
            "organization": f"org-{number % 3}",
            "published": "2025-06-01",
            "accessed": "2026-10-01",
            "license": "MIT",
            "sha256": hashlib.sha256(data).hexdigest(),
        })

    (folder / "documents.json").write_text(json.dumps(entries), encoding="utf-8")

    return folder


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
