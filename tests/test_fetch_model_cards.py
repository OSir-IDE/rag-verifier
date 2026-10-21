import datetime
import json
import urllib.error

import pytest

from evalgen.documents import load_documents
from tools.fetch_model_cards import (
    download,
    exclusion_reason,
    info_url,
    list_url,
    main,
    readme_url,
    select,
)


NOW = datetime.datetime(2026, 10, 21, 12, 0, tzinfo=datetime.timezone.utc)
TODAY = datetime.date(2026, 10, 21)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):

    def refuse(*args, **kwargs):
        raise AssertionError("tests must not touch the network")

    monkeypatch.setattr("urllib.request.urlopen", refuse)


class FakeClient:

    """
    Answers GET requests from a {url: bytes or Exception} table;
    any other URL fails the test.
    """

    def __init__(self, responses):

        self.responses = responses
        self.calls = []

    def get(self, url):

        self.calls.append(url)

        if url not in self.responses:
            raise AssertionError(f"unexpected URL: {url}")

        response = self.responses[url]

        if isinstance(response, Exception):
            raise response

        return response


def _info(repo_id, license="apache-2.0", created="2025-05-01T00:00:00.000Z", tags=(), base=None, sha=None):

    card = {"license": license}
    if base:
        card["base_model"] = base

    return {
        "id": repo_id,
        "sha": sha or f"commit-{repo_id.split('/')[-1]}",
        "createdAt": created,
        "tags": list(tags),
        "cardData": card,
    }


def _encode(data):

    return json.dumps(data).encode("utf-8")


def _responses(author, models):

    """
    models: list of (info dict, downloads). Adds list, info and README
    responses for one author.
    """

    responses = {
        list_url(author): _encode([{"id": info["id"], "downloads": downloads} for info, downloads in models]),
    }

    for info, _ in models:
        responses[info_url(info["id"])] = _encode(info)
        responses[readme_url(info["id"], info["sha"])] = f"# {info['id']}\n\nThe model handles 8,192 tokens.\n".encode()

    return responses


# ============================================================
# ELIGIBILITY
# ============================================================

@pytest.mark.parametrize(
    "info, author, reason",
    [
        (_info("acme/Model-7B"), "acme", None),
        (_info("acme/Model-7B", license="mit"), "acme", None),
        (_info("acme/Model-7B", license="llama3"), "acme", "license"),
        (_info("acme/Model-7B", license=None), "acme", "license"),
        (_info("acme/Model-7B", created="2024-12-31T23:59:59Z"), "acme", "created_before_2025"),
        (_info("acme/Model-7B-GGUF"), "acme", "quantized"),
        (_info("acme/Model-7B-AWQ"), "acme", "quantized"),
        (_info("acme/Model-7B", tags=["gptq"]), "acme", "quantized"),
        (_info("acme/Model-7B", tags=["4-bit"]), "acme", "quantized"),
        (_info("acme/Model-7B", tags=["base_model:quantized:acme/Model-7B-Base"]), "acme", "quantized"),
        (_info("Qwen/Qwen3-8B"), "Qwen", "qwen_family"),
        (_info("acme/Model-7B", base="Qwen/Qwen2.5-7B"), "acme", "qwen_family"),
        (_info("acme/Model-7B", tags=["base_model:finetune:Qwen/Qwen2.5-7B"]), "acme", "qwen_family"),
    ],
)
def test_exclusion_reason(info, author, reason):

    assert exclusion_reason(info, author) == reason


@pytest.mark.parametrize(
    "repo_id, author",
    [
        ("zai-org/GLM-5.2-FP8", "zai-org"),
        ("internlm/Intern-S2-Mobius-FP8", "internlm"),
        ("microsoft/Phi-4-mini-instruct-onnx", "microsoft"),
        ("acme/Model-7B-FP4", "acme"),
        ("acme/Model-7B-NVFP4", "acme"),
        ("acme/Model-7B-INT4", "acme"),
        ("acme/Model-7B-int8", "acme"),
        ("acme/Model-7B-W4A16", "acme"),
        ("acme/Model-7B-w8a8", "acme"),
        ("acme/Model-7B-quantized", "acme"),
    ],
)
def test_converted_versions_are_excluded_by_name(repo_id, author):

    assert exclusion_reason(_info(repo_id), author) == "quantized"


def test_new_markers_are_not_matched_in_tags():

    # An original repository that also ships ONNX or FP8 weights is
    # tagged "onnx"/"fp8" but is not a converted version (amendment 5:
    # the new markers apply to the repository name).
    assert exclusion_reason(_info("acme/Model-7B", tags=["onnx", "fp8", "safetensors"]), "acme") is None


def test_models_already_in_dev_docs_are_excluded():

    assert exclusion_reason(_info("allenai/OLMo-2-0425-1B"), "allenai", {"allenai/OLMo-2-0425-1B"}) == \
        "already_in_dev_docs"


# ============================================================
# SELECT
# ============================================================

def test_select_orders_by_downloads_breaks_ties_alphabetically_and_caps(tmp_path):

    models = [
        (_info("acme/c-model"), 500),
        (_info("acme/a-model"), 500),      # tie with c-model: a first
        (_info("acme/top-model"), 900),
        (_info("acme/old-model", created="2024-06-01T00:00:00Z"), 800),
        (_info("acme/q-model-GGUF"), 700),
        (_info("acme/small-model"), 10),
    ]
    client = FakeClient(_responses("acme", models))

    result = select(client, tmp_path, authors=["acme"], max_per_author=2, spares=1, now=NOW)
    block = result["authors"]["acme"]

    assert block["selected"] == ["acme/top-model", "acme/a-model"]
    assert block["spares"] == ["acme/c-model"]
    assert [m["id"] for m in block["models"]] == [
        "acme/top-model", "acme/old-model", "acme/q-model-GGUF",
        "acme/a-model", "acme/c-model", "acme/small-model",
    ]
    statuses = {m["id"]: m["status"] for m in block["models"]}
    assert statuses["acme/old-model"] == "excluded:created_before_2025"
    assert statuses["acme/q-model-GGUF"] == "excluded:quantized"
    assert statuses["acme/small-model"] == "not_evaluated"
    # The last model is never fetched: the selection was already full.
    assert info_url("acme/small-model") not in client.calls

    saved = json.loads((tmp_path / "candidates.json").read_text(encoding="utf-8"))
    assert saved == result
    assert saved["read_at"] == "2026-10-21T12:00:00+00:00"
    assert {m["id"]: m["downloads"] for m in saved["authors"]["acme"]["models"]}["acme/top-model"] == 900


def test_select_excludes_dev_docs_models(tmp_path):

    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "documents.json").write_text(json.dumps([
        {"doc_id": "doc01", "url": "https://huggingface.co/acme/top-model"},
        {"doc_id": "doc02", "url": "https://github.com/acme/repo/releases/tag/v1"},
    ]), encoding="utf-8")

    client = FakeClient(_responses("acme", [(_info("acme/top-model"), 900), (_info("acme/other"), 100)]))

    result = select(client, tmp_path / "out", authors=["acme"], dev_docs=dev, now=NOW)

    assert result["authors"]["acme"]["selected"] == ["acme/other"]
    assert result["rule"]["excluded_dev_docs_repos"] == ["acme/top-model"]


def test_select_refuses_to_read_candidates_twice(tmp_path):

    client = FakeClient(_responses("acme", [(_info("acme/a"), 1)]))
    select(client, tmp_path, authors=["acme"], now=NOW)

    with pytest.raises(FileExistsError):
        select(client, tmp_path, authors=["acme"], now=NOW)


# ============================================================
# DOWNLOAD
# ============================================================

def test_download_writes_documents_loadable_by_evalgen(tmp_path):

    models = [(_info("acme/a"), 3), (_info("acme/b", license="mit"), 2)]
    client = FakeClient(_responses("acme", models))

    select(client, tmp_path, authors=["acme"], now=NOW)
    entries, exclusions = download(client, tmp_path, today=TODAY)

    assert exclusions == []
    documents = load_documents(tmp_path)   # verifies every SHA-256

    assert [d.doc_id for d in documents] == ["acme__a", "acme__b"]
    assert documents[1].license == "mit"
    assert documents[0].organization == "acme"
    assert documents[0].published == "2025-05-01"
    assert documents[0].accessed == "2026-10-21"
    assert documents[0].url == "https://huggingface.co/acme/a/blob/commit-a/README.md"


def test_download_failure_moves_to_the_next_spare(tmp_path):

    models = [(_info("acme/a"), 3), (_info("acme/b"), 2), (_info("acme/c"), 1)]
    responses = _responses("acme", models)
    responses[readme_url("acme/a", "commit-a")] = urllib.error.HTTPError(
        readme_url("acme/a", "commit-a"), 404, "Not Found", {}, None,
    )
    responses[readme_url("acme/b", "commit-b")] = b"\xff\xfe not utf-8"
    client = FakeClient(responses)

    select(client, tmp_path, authors=["acme"], max_per_author=1, spares=2, now=NOW)
    entries, exclusions = download(client, tmp_path, today=TODAY)

    assert [e["doc_id"] for e in entries] == ["acme__c"]
    assert exclusions == [
        {"id": "acme/a", "reason": "download_failed:HTTP 404"},
        {"id": "acme/b", "reason": "not_utf8"},
    ]
    assert json.loads((tmp_path / "download_exclusions.json").read_text(encoding="utf-8")) == exclusions


def test_download_refuses_to_overwrite(tmp_path):

    client = FakeClient(_responses("acme", [(_info("acme/a"), 1)]))
    select(client, tmp_path, authors=["acme"], now=NOW)
    download(client, tmp_path, today=TODAY)

    with pytest.raises(FileExistsError):
        download(client, tmp_path, today=TODAY)


# ============================================================
# CLI
# ============================================================

def test_cli_prints_aggregates_only(tmp_path, capsys):

    client = FakeClient(_responses("acme", [(_info("acme/a"), 3), (_info("acme/b-GGUF"), 2)]))

    assert main(["select", "--out", str(tmp_path), "--authors", "acme"], client=client) == 0
    assert main(["download", "--out", str(tmp_path)], client=client) == 0

    output = capsys.readouterr().out

    assert "acme             selected 1, spares 0" in output
    assert "documents: 1  download exclusions: 0" in output
    # Never the model card text.
    assert "8,192 tokens" not in output
