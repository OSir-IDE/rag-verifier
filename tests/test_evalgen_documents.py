import hashlib
import json

import pytest

from evalgen.documents import (
    DocumentError,
    check_selection_criteria,
    load_documents,
    main,
    split_sentences,
)


def _entry(doc_id, file, data, overrides=None):

    entry = {
        "doc_id": doc_id,
        "file": file,
        "url": f"https://example.org/{doc_id}",
        "organization": "org-a",
        "published": "2025-03-01",
        "accessed": "2026-10-01",
        "license": "MIT",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    entry.update(overrides or {})

    return entry


def _folder(tmp_path, files, **overrides):

    entries = []

    for doc_id, data in files.items():
        (tmp_path / f"{doc_id}.txt").write_bytes(data)
        entries.append(_entry(doc_id, f"{doc_id}.txt", data, overrides.get(doc_id)))

    (tmp_path / "documents.json").write_text(json.dumps(entries), encoding="utf-8")

    return tmp_path


# ============================================================
# LOADING
# ============================================================

def test_load_documents_sorted_and_normalized(tmp_path):

    folder = _folder(tmp_path, {
        "b": "﻿Second doc.\r\nLine two.".encode("utf-8"),
        "a": "First doc.".encode("utf-8"),
    })

    documents = load_documents(folder)

    assert [document.doc_id for document in documents] == ["a", "b"]
    assert documents[0].text == "First doc."
    assert documents[1].text == "Second doc.\nLine two."


def test_sha256_mismatch_stops_loading(tmp_path):

    folder = _folder(tmp_path, {"a": b"Original text."})
    (folder / "a.txt").write_bytes(b"Edited text.")

    with pytest.raises(DocumentError, match="SHA-256 mismatch"):
        load_documents(folder)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"license": ""}, "'license'"),
        ({"published": "March 2025"}, "YYYY-MM-DD"),
        ({"file": "../outside.txt"}, "outside the document folder"),
    ],
)
def test_invalid_entries_are_rejected(tmp_path, overrides, message):

    folder = _folder(tmp_path, {"a": b"Text."}, a=overrides)

    with pytest.raises(DocumentError, match=message):
        load_documents(folder)


def test_duplicate_doc_id_is_rejected(tmp_path):

    data = b"Text."
    (tmp_path / "a.txt").write_bytes(data)
    (tmp_path / "documents.json").write_text(
        json.dumps([_entry("a", "a.txt", data), _entry("a", "a.txt", data)]),
        encoding="utf-8",
    )

    with pytest.raises(DocumentError, match="duplicate"):
        load_documents(tmp_path)


def test_hash_command_prints_file_hashes(tmp_path, capsys):

    folder = _folder(tmp_path, {"a": b"Text."})

    assert main(["hash", str(folder)]) == 0
    assert capsys.readouterr().out == (
        f"a.txt\t{hashlib.sha256(b'Text.').hexdigest()}\n"
    )


# ============================================================
# SELECTION CRITERIA
# ============================================================

def test_selection_criteria_report_problems(tmp_path):

    folder = _folder(
        tmp_path,
        {"a": b"One.", "b": b"Two."},
        b={"published": "2024-12-31"},
    )

    problems = check_selection_criteria(load_documents(folder))

    assert "2 documents, need at least 20" in problems
    assert "1 organizations, need at least 3" in problems
    assert any("b: published 2024-12-31" in problem for problem in problems)


def test_selection_criteria_pass(tmp_path):

    files = {f"d{i:02d}": f"Doc {i}.".encode() for i in range(20)}
    overrides = {doc_id: {"organization": f"org-{i % 3}"} for i, doc_id in enumerate(files)}

    folder = _folder(tmp_path, files, **overrides)

    assert check_selection_criteria(load_documents(folder)) == []


# ============================================================
# SENTENCE SPLITTING
# ============================================================

def test_split_prose_into_sentences():

    assert split_sentences(
        "The model scored 7/10 on the suite. Memory use was 72 KiB per shard! "
        "Is it stable? Yes."
    ) == [
        "The model scored 7/10 on the suite.",
        "Memory use was 72 KiB per shard!",
        "Is it stable?",
        "Yes.",
    ]


def test_abbreviations_decimals_and_versions_do_not_split():

    assert split_sentences(
        "Latency improved, e.g. Linux builds use 2.5 GB less. "
        "Release v2.1 adds a cache, approx. 8,192 tokens."
    ) == [
        "Latency improved, e.g. Linux builds use 2.5 GB less.",
        "Release v2.1 adds a cache, approx. 8,192 tokens.",
    ]


def test_bullets_become_sentences_and_lines_are_joined():

    assert split_sentences(
        "Changes in this release:\n"
        "- The context window grew to 32,768 tokens.\n"
        "* Batch size limit was\n"
        "  raised to 64.\n"
        "1. Fixed a crash.\n"
    ) == [
        "Changes in this release:",
        "The context window grew to 32,768 tokens.",
        "Batch size limit was raised to 64.",
        "Fixed a crash.",
    ]


def test_code_headings_and_tables_are_skipped():

    assert split_sentences(
        "# Results\n"
        "\n"
        "| Model | Score |\n"
        "|---|---|\n"
        "| A | 7/10 |\n"
        "\n"
        "```python\n"
        "x = 7 / 10\n"
        "```\n"
        "\n"
        "The benchmark has 10 tasks.\n"
    ) == ["The benchmark has 10 tasks."]


def test_split_is_deterministic():

    text = "One sentence. Another one.\n\n- A bullet.\n"

    assert split_sentences(text) == split_sentences(text)
