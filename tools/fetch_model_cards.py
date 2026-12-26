"""
Select and download Hugging Face model cards by the rule of
PREREGISTRATION_EVAL.md, amendment 2 (standard library only).

Two steps, run by Orfeo:

    python tools/fetch_model_cards.py select   --out data/holdout --dev-docs dev_docs
    python tools/fetch_model_cards.py download --out data/holdout

select
    For every author: list the models with their download counts,
    sort them by downloads (ties: repository id, alphabetical), check
    each one against the rule on the repository metadata, and keep
    the first --max-per-author eligible ones plus up to --spares
    eligible spares. Writes <out>/candidates.json once, with the read
    date; refuses if it already exists (download counts change over
    time and must not be read again).

download
    Reads candidates.json and downloads the README of every selected
    model at the recorded commit. A model that cannot be downloaded is
    recorded as excluded with its reason and replaced by the next
    eligible spare, in order. Writes the texts and <out>/documents.json
    in the format of evalgen/documents.py (with SHA-256).

Eligibility (amendment 2, point 2): licence apache-2.0 or mit;
repository created on or after 2025-01-01; not a quantization or
converted version (markers extended by amendment 5); not Qwen
(author Qwen or a Qwen base model); not already in dev_docs.

Extension (amendment 12), before select and after download:

    python tools/fetch_model_cards.py authors --out tools/autori_aggiunti.json
    python tools/fetch_model_cards.py merge   --sources data/holdout data/holdout_extra --out data/holdout2

authors
    Pick the new authors by rule, from repository metadata only:
    see select_authors.

merge
    Copy the documents of several folders into a new one.

Output on stdout is aggregate only: counts and reasons, never text.
"""

import argparse
import datetime
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path


ENDPOINT = "https://huggingface.co"

# Amendment 2, point 3.
HOLDOUT_AUTHORS = (
    "mistralai", "openai", "zai-org", "microsoft", "allenai",
    "baidu", "MiniMaxAI", "internlm", "XiaomiMiMo", "ByteDance-Seed",
)

MAX_PER_AUTHOR = 6
SPARES = 6
LICENSES = ("apache-2.0", "mit")
CREATED_FROM = "2025-01-01"

# Amendment 2, point 2: quantization markers, matched in the
# repository name and in its tags (case-insensitive).
QUANTIZATION_MARKERS = (
    "gguf", "awq", "gptq", "bitsandbytes", "bnb", "exl2", "mlx",
    "4bit", "8bit", "4-bit", "8-bit",
)

# Amendment 5: converted versions, matched in the repository name
# only. Tags like "onnx" or "fp8" also appear on original repositories
# that merely ship extra weights.
NAME_ONLY_QUANTIZATION_MARKERS = (
    "fp8", "fp4", "nvfp4", "int4", "int8", "w4a16", "w8a8", "onnx", "quantized",
)

# Amendment 12: authors already used, in the holdout or in dev_docs.
DEV_AUTHORS = (
    "vllm-project", "huggingface", "ibm-granite", "HuggingFaceTB", "deepseek-ai",
)

NEW_AUTHORS = 10
MIN_MODELS_PER_AUTHOR = 3
RANKING_SIZE = 1000
# One ranking for every pair. A single ranking over all licences is
# mostly made of excluded models and yielded 3 authors.
RANKING_TASKS = ("text-generation", "image-text-to-text")

CANDIDATES_NAME = "candidates.json"
DOCUMENTS_NAME = "documents.json"

_HF_REPO = re.compile(r"https?://huggingface\.co/([^/\s]+/[^/\s]+)")


# ============================================================
# HTTP
# ============================================================

class HttpClient:

    """
    Minimal GET client. Tests replace it with a fake one, so no test
    touches the network.
    """

    def __init__(self, timeout=30):

        self.timeout = timeout

    def get(self, url):

        request = urllib.request.Request(url, headers={"User-Agent": "rag-verifier-fetch/0.2"})

        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return response.read()


def _json(client, url):

    return json.loads(client.get(url).decode("utf-8"))


def list_url(author, endpoint=ENDPOINT):

    query = urllib.parse.urlencode({
        "author": author, "sort": "downloads", "direction": "-1", "limit": "1000",
    })

    return f"{endpoint}/api/models?{query}"


def info_url(repo_id, endpoint=ENDPOINT):

    return f"{endpoint}/api/models/{repo_id}"


def ranking_url(task, license, size=RANKING_SIZE, endpoint=ENDPOINT):

    query = urllib.parse.urlencode({
        "pipeline_tag": task, "filter": f"license:{license}", "sort": "downloads", "direction": "-1",
        "limit": str(size), "full": "true", "cardData": "true",
    })

    return f"{endpoint}/api/models?{query}"


def organization_url(name, endpoint=ENDPOINT):

    return f"{endpoint}/api/organizations/{name}/overview"


def readme_url(repo_id, commit, endpoint=ENDPOINT):

    return f"{endpoint}/{repo_id}/raw/{commit}/README.md"


# ============================================================
# ELIGIBILITY
# ============================================================

def dev_docs_repos(dev_docs):

    """
    Repository ids ("org/name") of the Hugging Face documents listed
    in <dev_docs>/documents.json.
    """

    path = Path(dev_docs) / DOCUMENTS_NAME

    if not path.is_file():
        return set()

    entries = json.loads(path.read_text(encoding="utf-8-sig"))

    return {
        match.group(1)
        for entry in entries
        if isinstance(entry, dict)
        for match in [_HF_REPO.match(str(entry.get("url", "")))]
        if match
    }


def _license(info):

    card = info.get("cardData") or {}

    if isinstance(card.get("license"), str):
        return card["license"].lower()

    for tag in info.get("tags") or []:
        if tag.startswith("license:"):
            return tag.split(":", 1)[1].lower()

    return None


def _base_models(info):

    card = info.get("cardData") or {}
    base = card.get("base_model") or []
    bases = [base] if isinstance(base, str) else list(base)

    for tag in info.get("tags") or []:
        if tag.startswith("base_model:"):
            bases.append(tag.split(":")[-1])

    return [str(b) for b in bases]


def exclusion_reason(info, author, excluded_repos=()):

    """
    None if the repository is eligible, otherwise the reason.
    """

    repo_id = info.get("id", "")
    name = repo_id.split("/")[-1].lower()
    tags = [str(tag).lower() for tag in info.get("tags") or []]

    if repo_id in excluded_repos:
        return "already_in_dev_docs"

    if _license(info) not in LICENSES:
        return "license"

    if str(info.get("createdAt", ""))[:10] < CREATED_FROM:
        return "created_before_2025"

    if any(marker in name for marker in QUANTIZATION_MARKERS + NAME_ONLY_QUANTIZATION_MARKERS) \
            or any(marker in tag for tag in tags for marker in QUANTIZATION_MARKERS) \
            or any(tag.startswith("base_model:quantized:") for tag in tags):
        return "quantized"

    if author.lower() == "qwen" or any(base.lower().startswith("qwen/") for base in _base_models(info)):
        return "qwen_family"

    if not info.get("sha"):
        return "no_commit"

    return None


# ============================================================
# AUTHORS (amendment 12)
# ============================================================

def _is_organization(client, name, endpoint):

    try:
        client.get(organization_url(name, endpoint))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise

    return True


def select_authors(client, path, count=NEW_AUTHORS, min_models=MIN_MODELS_PER_AUTHOR,
                   used=HOLDOUT_AUTHORS + DEV_AUTHORS, now=None, endpoint=ENDPOINT):

    """
    At most `count` authors, in order of downloads, from the rankings of
    the most downloaded models (RANKING_TASKS x LICENSES) that: were not used before, are Hugging Face
    organizations, and have at least `min_models` models in the rankings
    that pass exclusion_reason and are not derived from a model of
    another author. An author's position is that of its first such
    model. Written once; refuses to overwrite.
    """

    path = Path(path)

    if path.exists():
        raise FileExistsError(f"{path} already exists: the ranking is read only once")

    now = now or datetime.datetime.now(datetime.timezone.utc)
    urls = [ranking_url(task, license, endpoint=endpoint) for task in RANKING_TASKS for license in LICENSES]
    listed = {info["id"]: info for url in urls for info in _json(client, url)}
    ranking = sorted(
        listed.values(),
        key=lambda m: (-int(m.get("downloads") or 0), m["id"]),
    )
    used = {name.lower() for name in used}
    models = {}
    reasons = Counter()

    for info in ranking:

        author = info["id"].split("/")[0]

        if "/" not in info["id"] or author.lower() in used:
            reasons["author_already_used"] += 1
            continue

        reason = exclusion_reason(info, author)

        if reason is None and any(
            base.split("/")[0].lower() != author.lower() for base in _base_models(info)
        ):
            reason = "derived_from_another_author"

        if reason:
            reasons[reason] += 1
        else:
            models.setdefault(author, []).append(info["id"])

    chosen = []
    not_organizations = []

    for author, ids in models.items():

        if len(chosen) >= count:
            break

        if len(ids) < min_models:
            continue

        if _is_organization(client, author, endpoint):
            chosen.append(author)
        else:
            not_organizations.append(author)

    result = {
        "read_at": now.isoformat(timespec="seconds"),
        "rule": {
            "source": "PREREGISTRATION_EVAL.md, amendment 12",
            "rankings": urls,
            "models_in_ranking": len(ranking),
            "authors": count,
            "min_models_per_author": min_models,
            "used_authors": sorted(used),
        },
        "authors": chosen,
        "eligible_models": {author: models[author] for author in chosen},
        "not_organizations": not_organizations,
        "excluded_models": dict(sorted(reasons.items())),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return result


# ============================================================
# SELECT
# ============================================================

def select(client, out_dir, authors=HOLDOUT_AUTHORS, dev_docs=None,
           max_per_author=MAX_PER_AUTHOR, spares=SPARES, now=None, endpoint=ENDPOINT):

    """
    Build and write candidates.json. Returns its content.
    """

    out_dir = Path(out_dir)
    path = out_dir / CANDIDATES_NAME

    if path.exists():
        raise FileExistsError(f"{path} already exists: candidates are read only once")

    now = now or datetime.datetime.now(datetime.timezone.utc)
    excluded_repos = dev_docs_repos(dev_docs) if dev_docs else set()

    result = {
        "read_at": now.isoformat(timespec="seconds"),
        "rule": {
            "source": "PREREGISTRATION_EVAL.md, amendment 2",
            "licenses": list(LICENSES),
            "created_from": CREATED_FROM,
            "quantization_markers": list(QUANTIZATION_MARKERS),
            "quantization_markers_name_only": list(NAME_ONLY_QUANTIZATION_MARKERS),
            "max_per_author": max_per_author,
            "spares": spares,
            "excluded_dev_docs_repos": sorted(excluded_repos),
        },
        "authors": {},
    }

    for author in authors:

        listed = _json(client, list_url(author, endpoint))
        ordered = sorted(
            ({"id": m["id"], "downloads": int(m.get("downloads") or 0)} for m in listed),
            key=lambda m: (-m["downloads"], m["id"]),
        )

        eligible = []

        for model in ordered:

            if len(eligible) >= max_per_author + spares:
                model["status"] = "not_evaluated"
                continue

            info = _json(client, info_url(model["id"], endpoint))
            reason = exclusion_reason(info, author, excluded_repos)

            model.update({
                "created_at": str(info.get("createdAt", "")),
                "license": _license(info),
                "commit": info.get("sha"),
            })

            if reason:
                model["status"] = f"excluded:{reason}"
            else:
                model["status"] = "eligible"
                eligible.append(model["id"])

        result["authors"][author] = {
            "models": ordered,
            "selected": eligible[:max_per_author],
            "spares": eligible[max_per_author:],
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return result


# ============================================================
# DOWNLOAD
# ============================================================

def _doc_id(repo_id):

    return repo_id.replace("/", "__")


def download(client, out_dir, today=None, endpoint=ENDPOINT):

    """
    Download the selected model cards and write documents.json.
    Returns (documents entries, download exclusions).
    """

    out_dir = Path(out_dir)
    documents_path = out_dir / DOCUMENTS_NAME

    if documents_path.exists():
        raise FileExistsError(f"{documents_path} already exists")

    candidates = json.loads((out_dir / CANDIDATES_NAME).read_text(encoding="utf-8"))
    max_per_author = candidates["rule"]["max_per_author"]
    accessed = (today or datetime.date.today()).isoformat()

    entries = []
    exclusions = []

    for author, block in candidates["authors"].items():

        models = {m["id"]: m for m in block["models"]}
        queue = list(block["selected"]) + list(block["spares"])
        kept = 0

        for repo_id in queue:

            if kept >= max_per_author:
                break

            model = models[repo_id]

            try:
                data = client.get(readme_url(repo_id, model["commit"], endpoint))
                data.decode("utf-8")
            except urllib.error.HTTPError as error:
                exclusions.append({"id": repo_id, "reason": f"download_failed:HTTP {error.code}"})
                continue
            except UnicodeDecodeError:
                exclusions.append({"id": repo_id, "reason": "not_utf8"})
                continue
            except (urllib.error.URLError, OSError) as error:
                exclusions.append({"id": repo_id, "reason": f"download_failed:{type(error).__name__}"})
                continue

            file_name = f"{_doc_id(repo_id)}.md"
            (out_dir / file_name).write_bytes(data)

            entries.append({
                "doc_id": _doc_id(repo_id),
                "file": file_name,
                "url": f"{endpoint}/{repo_id}/blob/{model['commit']}/README.md",
                "organization": author,
                "published": model["created_at"][:10],
                "accessed": accessed,
                "license": model["license"],
                "sha256": hashlib.sha256(data).hexdigest(),
            })
            kept += 1

    documents_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "download_exclusions.json").write_text(
        json.dumps(exclusions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )

    return entries, exclusions


# ============================================================
# MERGE (amendment 12)
# ============================================================

def merge(sources, out_dir):

    """
    Copy the documents of `sources` into a new folder, checking every
    SHA-256. Returns the entries of the new documents.json.
    """

    out_dir = Path(out_dir)

    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists")

    entries = []
    texts = {}

    for source in map(Path, sources):
        for entry in json.loads((source / DOCUMENTS_NAME).read_text(encoding="utf-8-sig")):

            data = (source / entry["file"]).read_bytes()

            if hashlib.sha256(data).hexdigest() != entry["sha256"].lower():
                raise ValueError(f"SHA-256 mismatch: {entry['doc_id']}")

            if entry["file"] in texts:
                raise ValueError(f"duplicate document: {entry['doc_id']}")

            texts[entry["file"]] = data
            entries.append(entry)

    out_dir.mkdir(parents=True)

    for name, data in texts.items():
        (out_dir / name).write_bytes(data)

    (out_dir / DOCUMENTS_NAME).write_text(
        json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return entries


# ============================================================
# CLI
# ============================================================

def main(argv=None, client=None):

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    select_parser = sub.add_parser("select", help="write candidates.json")
    select_parser.add_argument("--out", required=True)
    select_parser.add_argument("--dev-docs", help="folder whose documents.json lists models to exclude")
    select_parser.add_argument("--authors", nargs="+", default=list(HOLDOUT_AUTHORS))
    select_parser.add_argument("--max-per-author", type=int, default=MAX_PER_AUTHOR)
    select_parser.add_argument("--spares", type=int, default=SPARES)

    download_parser = sub.add_parser("download", help="download texts and write documents.json")
    download_parser.add_argument("--out", required=True)

    authors_parser = sub.add_parser("authors", help="pick new authors by rule (amendment 12)")
    authors_parser.add_argument("--out", required=True)

    merge_parser = sub.add_parser("merge", help="copy the documents of several folders into a new one")
    merge_parser.add_argument("--sources", nargs="+", required=True)
    merge_parser.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    client = client or HttpClient()

    if args.command == "authors":

        result = select_authors(client, args.out)
        print(f"read at: {result['read_at']}  models in ranking: {result['rule']['models_in_ranking']}")
        print(f"excluded models: {result['excluded_models']}")

        for author in result["authors"]:
            print(f"  {author:<24} eligible models in ranking: {len(result['eligible_models'][author])}")

        return 0

    if args.command == "merge":

        entries = merge(args.sources, args.out)
        print(f"documents: {len(entries)}  organizations: {len({e['organization'] for e in entries})}")

        return 0

    if args.command == "select":

        result = select(client, args.out, args.authors, args.dev_docs, args.max_per_author, args.spares)
        print(f"read at: {result['read_at']}")

        for author, block in result["authors"].items():
            statuses = Counter(m["status"] for m in block["models"])
            print(f"  {author:<16} selected {len(block['selected'])}, spares {len(block['spares'])}, "
                  f"{dict(sorted(statuses.items()))}")

        return 0

    entries, exclusions = download(client, args.out)
    print(f"documents: {len(entries)}  download exclusions: {len(exclusions)}")

    for author, count in sorted(Counter(e["organization"] for e in entries).items()):
        print(f"  {author:<16} {count}")

    for reason, count in sorted(Counter(e["reason"] for e in exclusions).items()):
        print(f"  excluded {reason}: {count}")

    return 0


if __name__ == "__main__":

    sys.exit(main())
