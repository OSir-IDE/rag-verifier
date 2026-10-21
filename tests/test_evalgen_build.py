import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from evalgen.build import (
    GenerationConfig,
    build,
    default_quotas,
)
from evalgen.detector import IN_SCOPE_KINDS, OUT_OF_SCOPE_KINDS, detect, sentence_candidate
from evalgen.operators import find_subject


SUBJECTS = [
    "The cache index", "The optimizer state", "The tokenizer table",
    "The router buffer", "The embedding store", "The scheduler queue",
]


def _document_text(doc_number):

    """
    A synthetic development document with every kind of candidate
    plus plain sentences. Values vary with the document number.
    """

    lines = []

    for i, subject in enumerate(SUBJECTS):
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

    folder = tmp_path / "docs"
    folder.mkdir()
    entries = []

    for number in range(6):
        data = _document_text(number).encode("utf-8")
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


def _config(seed=7, n_in=20, n_out=10, cap=15):

    return GenerationConfig(
        seed=seed,
        in_scope_quotas=default_quotas(n_in),
        out_of_scope_quotas=default_quotas(n_out),
        max_per_document=cap,
    )


def _items(out_dir):

    return [
        json.loads(line)
        for line in (out_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    ]


# ============================================================
# QUOTAS
# ============================================================

@pytest.mark.parametrize(
    "n, expected",
    [
        (300, [70, 70, 50, 50, 60]),
        (150, [35, 35, 25, 25, 30]),
        (50, [12, 12, 8, 8, 10]),
    ],
)
def test_default_quotas(n, expected):

    quotas = default_quotas(n)

    assert [quotas[s] for s in (
        "entailment", "contradiction", "neutral_subject", "neutral_slot", "conflict",
    )] == expected
    assert sum(quotas.values()) == n


# ============================================================
# REPRODUCIBILITY
# ============================================================

def test_same_seed_gives_byte_identical_files(docs_folder, tmp_path):

    build(docs_folder, _config(seed=7), tmp_path / "a")
    build(docs_folder, _config(seed=7), tmp_path / "b")

    for name in ("items.jsonl", "manifest.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_different_seeds_give_different_files(docs_folder, tmp_path):

    build(docs_folder, _config(seed=7), tmp_path / "a")
    build(docs_folder, _config(seed=8), tmp_path / "b")

    assert (tmp_path / "a" / "items.jsonl").read_bytes() != (tmp_path / "b" / "items.jsonl").read_bytes()


def test_same_seed_identical_across_processes_and_hash_seeds(docs_folder, tmp_path):

    # Set iteration order depends on PYTHONHASHSEED; the output must not.
    script = Path(__file__).resolve().parents[1] / "tools" / "generate_eval.py"

    for name, hash_seed in (("a", "1"), ("b", "2")):
        completed = subprocess.run(
            [sys.executable, str(script), str(docs_folder),
             "--seed", "7", "--n-in-scope", "20", "--n-out-of-scope", "10",
             "--out", str(tmp_path / name)],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr

    for name in ("items.jsonl", "manifest.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_cli_prints_only_aggregates_and_flags_shortfall(docs_folder, tmp_path, capsys):

    from tools.generate_eval import main

    status = main([str(docs_folder), "--seed", "7", "--n-in-scope", "500", "--out", str(tmp_path / "out")])
    output = capsys.readouterr().out

    assert status == 1
    assert "SHORTFALL" in output
    assert "items:" in output
    # No claim or evidence text on stdout.
    assert "KiB per shard" not in output


def test_output_is_utf8_without_bom_and_unix_newlines(docs_folder, tmp_path):

    build(docs_folder, _config(), tmp_path / "out")

    for name in ("items.jsonl", "manifest.json"):
        data = (tmp_path / "out" / name).read_bytes()
        assert not data.startswith(b"\xef\xbb\xbf")
        assert b"\r\n" not in data


# ============================================================
# CONTENT
# ============================================================

def test_quotas_are_met_and_cap_respected(docs_folder, tmp_path):

    manifest = build(docs_folder, _config(n_in=20, n_out=10, cap=15), tmp_path / "out")
    items = _items(tmp_path / "out")

    assert manifest["shortfall"] == {"in_scope": {}, "out_of_scope": {}}
    assert manifest["produced"]["in_scope"] == default_quotas(20)
    assert manifest["produced"]["out_of_scope"] == default_quotas(10)
    assert manifest["max_claims_in_one_document"] <= 15

    per_document = {}
    for item in items:
        per_document[item["doc_id"]] = per_document.get(item["doc_id"], 0) + 1

    assert max(per_document.values()) <= 15


def test_small_cap_limits_documents_and_reports_shortfall(docs_folder, tmp_path):

    manifest = build(docs_folder, _config(n_in=60, n_out=10, cap=5), tmp_path / "out")

    assert manifest["max_claims_in_one_document"] == 5
    assert manifest["items"]["count"] == 30
    assert sum(manifest["shortfall"]["in_scope"].values()) == 30
    assert manifest["exclusions"]["document_cap"] > 0


def test_ids_are_sequential_and_unique(docs_folder, tmp_path):

    build(docs_folder, _config(), tmp_path / "out")
    ids = [item["id"] for item in _items(tmp_path / "out")]

    assert ids == [f"{n:04d}" for n in range(1, len(ids) + 1)]


def test_groups_and_kinds_are_consistent(docs_folder, tmp_path):

    build(docs_folder, _config(), tmp_path / "out")

    for item in _items(tmp_path / "out"):

        expected = {
            "in_scope": IN_SCOPE_KINDS,
            "out_of_scope": OUT_OF_SCOPE_KINDS,
            "polarity": ("polarity",),
        }[item["gruppo"]]

        assert item["tipo_ancora"] in expected


def _same_kind_in(sentence, kind):

    return any(quantity.kind == kind for quantity in detect(sentence))


def test_labels_match_construction(docs_folder, tmp_path):

    build(docs_folder, _config(), tmp_path / "out")
    items = _items(tmp_path / "out")

    assert {item["strato"] for item in items} == {
        "entailment", "contradiction", "neutral_subject", "neutral_slot", "conflict",
    }

    for item in items:

        pool = item["pool"]
        positions = item["posizione_sorgente"]
        sources = [pool[p] for p in positions]
        distractors = [s for i, s in enumerate(pool) if i not in positions]
        kind = item["tipo_ancora"]

        assert len(pool) == 5
        assert item["claim"] not in distractors

        if item["strato"] == "entailment":
            assert item["etichetta"] == "entailment"
            assert sources == [item["claim"]]

        elif item["strato"] == "contradiction":
            assert item["etichetta"] == "contradiction"
            assert len(sources) == 1 and sources[0] != item["claim"]
            assert sentence_candidate(sources[0]).quantity.value != \
                sentence_candidate(item["claim"]).quantity.value

        elif item["strato"] == "conflict":
            assert item["etichetta"] == "conflict"
            assert len(sources) == 2 and sources[0] != sources[1]
            assert item["claim"] in sources

        elif item["strato"] == "neutral_slot":
            assert item["etichetta"] == "neutral"
            assert sources == []
            assert not any(_same_kind_in(s, kind) for s in pool)

        elif item["strato"] == "neutral_subject":
            assert item["etichetta"] == "neutral"
            assert len(sources) == 1 and sources[0] != item["claim"]
            subject = item["claim"][slice(*find_subject(item["claim"]))].lower()
            for sentence in distractors:
                span = find_subject(sentence)
                if span and sentence[slice(*span)].lower() == subject:
                    assert not _same_kind_in(sentence, kind)


# ============================================================
# MANIFEST
# ============================================================

def test_manifest_records_hashes_and_config(docs_folder, tmp_path):

    manifest = build(docs_folder, _config(seed=7), tmp_path / "out")
    items_bytes = (tmp_path / "out" / "items.jsonl").read_bytes()

    assert manifest["items"]["sha256"] == hashlib.sha256(items_bytes).hexdigest()
    assert manifest["config"]["seed"] == 7
    assert [d["doc_id"] for d in manifest["documents"]] == [f"doc{n}" for n in range(6)]
    assert all(len(d["sha256"]) == 64 for d in manifest["documents"])
    assert manifest["models"] == {}
    assert json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8")) == manifest


def test_refuses_to_overwrite(docs_folder, tmp_path):

    build(docs_folder, _config(), tmp_path / "out")

    with pytest.raises(FileExistsError):
        build(docs_folder, _config(), tmp_path / "out")
