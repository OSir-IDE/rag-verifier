"""
Load the frozen document list and split documents into sentences.

A document folder (dev_docs/ for development, a folder under data/
for the holdout) contains `documents.json`:

    [
      {"doc_id": "...", "file": "relative/path.txt", "url": "...",
       "organization": "...", "published": "YYYY-MM-DD",
       "accessed": "YYYY-MM-DD", "license": "...", "sha256": "..."}
    ]

and the plain-text files it lists. Every load verifies the SHA-256
of each file, so a changed document stops the generator.

Print the hashes to fill in documents.json with:

    python -m evalgen.documents hash dev_docs
"""

import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path


MANIFEST_NAME = "documents.json"

REQUIRED_FIELDS = (
    "doc_id",
    "file",
    "url",
    "organization",
    "published",
    "accessed",
    "license",
    "sha256",
)

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class DocumentError(ValueError):
    pass


@dataclass(frozen=True)
class Document:

    doc_id: str
    file: str
    url: str
    organization: str
    published: str
    accessed: str
    license: str
    sha256: str
    text: str

    @property
    def sentences(self):

        return split_sentences(self.text)


# ============================================================
# LOADING
# ============================================================

def sha256_file(path):

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_text(text):

    """
    NFC, Unix newlines, no BOM, non-breaking spaces as spaces.
    """

    text = text.lstrip("﻿")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ")

    return unicodedata.normalize("NFC", text)


def _read_manifest(folder):

    path = Path(folder) / MANIFEST_NAME

    if not path.is_file():
        raise DocumentError(f"missing {path}")

    entries = json.loads(path.read_text(encoding="utf-8-sig"))

    if not isinstance(entries, list):
        raise DocumentError(f"{path}: expected a list of documents")

    return entries


def _resolve_file(folder, relative):

    folder = Path(folder).resolve()
    path = (folder / relative).resolve()

    # Files must live inside the document folder.
    if folder not in path.parents:
        raise DocumentError(f"file outside the document folder: {relative}")

    return path


def load_documents(folder):

    """
    Load and verify every document listed in documents.json,
    sorted by doc_id.
    """

    documents = []
    seen = set()

    for index, entry in enumerate(_read_manifest(folder), start=1):

        for field in REQUIRED_FIELDS:
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise DocumentError(f"entry {index}: '{field}' must be a non-empty string")

        for field in ("published", "accessed"):
            if not DATE_PATTERN.match(entry[field]):
                raise DocumentError(f"entry {index}: '{field}' must be YYYY-MM-DD")

        if entry["doc_id"] in seen:
            raise DocumentError(f"duplicate doc_id: {entry['doc_id']}")

        seen.add(entry["doc_id"])

        path = _resolve_file(folder, entry["file"])

        if not path.is_file():
            raise DocumentError(f"{entry['doc_id']}: file not found: {entry['file']}")

        actual = sha256_file(path)

        if actual != entry["sha256"].lower():
            raise DocumentError(
                f"{entry['doc_id']}: SHA-256 mismatch "
                f"(documents.json {entry['sha256']}, file {actual})"
            )

        text = normalize_text(path.read_bytes().decode("utf-8"))

        documents.append(Document(
            text=text,
            **{field: entry[field] for field in REQUIRED_FIELDS},
        ))

    return sorted(documents, key=lambda document: document.doc_id)


def check_selection_criteria(
    documents,
    min_documents=20,
    min_organizations=3,
    published_from="2025-01-01",
):

    """
    Selection criteria of PREREGISTRATION_EVAL.md §4.1 that can be
    checked mechanically. Returns a list of problems (empty if
    none). Licences must still be verified file by file.
    """

    problems = []

    if len(documents) < min_documents:
        problems.append(f"{len(documents)} documents, need at least {min_documents}")

    organizations = {document.organization for document in documents}

    if len(organizations) < min_organizations:
        problems.append(
            f"{len(organizations)} organizations, need at least {min_organizations}"
        )

    for document in documents:
        if document.published < published_from:
            problems.append(f"{document.doc_id}: published {document.published} before {published_from}")

    return problems


# ============================================================
# SENTENCE SPLITTING
# ============================================================

# Tokens ending in "." that do not end a sentence.
ABBREVIATIONS = {
    "e.g.", "i.e.", "etc.", "vs.", "approx.", "fig.", "no.",
    "cf.", "al.", "dr.", "mr.", "ms.", "inc.", "ltd.", "jr.",
}

BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")

# "**" and "_" around a sentence belong to it ("... inputs. **Replay** ...").
BOUNDARY = re.compile(r"[.!?][\"')\]]?[*_]*\s+(?=[*_]*[\"'(\[]?[A-Z0-9])")

# A line break tag at the end of a line is layout, not text.
TRAILING_BR = re.compile(r"(?:<br\s*/?>\s*)+$", re.IGNORECASE)


def _blocks(text):

    """
    Split text into prose blocks. Skips fenced code, Markdown
    headings and table rows; each bullet item is its own block.
    """

    blocks = []
    current = []
    in_code = False

    def flush():
        if current:
            blocks.append(" ".join(current))
            current.clear()

    for line in text.split("\n"):

        stripped = line.strip()

        if stripped.startswith("```"):
            flush()
            in_code = not in_code
            continue

        if in_code:
            continue

        if not stripped or stripped.startswith("#") or stripped.startswith("|"):
            flush()
            continue

        if BULLET.match(line):
            flush()
            stripped = BULLET.sub("", line).strip()

        text_only = TRAILING_BR.sub("", stripped).strip()

        if text_only:
            current.append(text_only)

        if text_only != stripped:
            flush()

    flush()

    return blocks


def split_sentences(text):

    """
    Deterministic, rule-based sentence splitter.

    Known limits: abbreviations outside ABBREVIATIONS split a
    sentence; sentences starting with a lowercase letter are
    joined to the previous one.
    """

    sentences = []

    for block in _blocks(normalize_text(text)):

        block = " ".join(block.split())
        start = 0

        for match in BOUNDARY.finditer(block):

            candidate = block[start:match.end()].strip()
            last_token = candidate.split()[-1].lower() if candidate else ""

            if last_token in ABBREVIATIONS:
                continue

            sentences.append(candidate)
            start = match.end()

        tail = block[start:].strip()

        if tail:
            sentences.append(tail)

    return sentences


# ============================================================
# CLI
# ============================================================

def main(argv=None):

    argv = sys.argv[1:] if argv is None else argv

    if len(argv) != 2 or argv[0] != "hash":
        print("usage: python -m evalgen.documents hash <folder>", file=sys.stderr)
        return 2

    for entry in _read_manifest(argv[1]):
        path = _resolve_file(argv[1], entry["file"])
        print(f"{entry['file']}\t{sha256_file(path)}")

    return 0


if __name__ == "__main__":

    sys.exit(main())
