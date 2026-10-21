"""
Run the four arms (PREREGISTRATION_EVAL.md §5) on one items.jsonl.

    A1 pipeline        stored ranking (top 3) + relation verifier (Qwen) + symbolic
    A2 Qwen direct     stored ranking (top 3) + direct prompt, one generation
    A3 no Qwen filter  stored ranking (top 3) + relation always accepted + symbolic
    A4 symbolic only   all evidence, no ranker, relation always accepted + symbolic

Backends are injected as factories, so tests use fakes and no model is
loaded here:

    backends = {
        "ranker":   () -> object with rank(claim, evidence_sentences) [and close()],
        "relation": () -> RelationVerifier [and close()],
        "direct":   () -> object with generate(prompt) -> str [and close()],
    }

One model at a time: the ranker runs once and its order is stored in
ranking.jsonl (indices and scores, no text) before it is closed; A1 and
A2 each load their own Qwen (two separate loads) and close it.

Output in <out_dir>:

    run_manifest.json      identity of the run (items hash, commit,
                           revisions, prompt hash, max_new_tokens, ...)
    ranking.jsonl          {"id", "order", "scores"} per item
    results/<arm>.jsonl    one line per item: id, arm, prediction, and
                           decision_stage (A1, A3, A4) or raw_output (A2)

Every line is flushed to disk at once. A rerun skips the ids already
written, drops a truncated last line, and refuses to continue if the
identity of the run changed. An exception on one item gives the
prediction "error" with the exception type only (messages can contain
claim text). Nothing here prints item text.
"""

import hashlib
import json
import os
from pathlib import Path

from rag_verifier import RAGVerifier
from rag_verifier.relation import RelationDecision, RelationVerifier

from .direct_prompt import build_prompt, extract_label


ARMS = ("A1", "A2", "A3", "A4")

# A3 and A4 need no model; A1 and A2 each need Qwen.
ARM_ORDER = ("A3", "A4", "A1", "A2")
GPU_ARMS = ("A1", "A2")
RANKED_ARMS = ("A1", "A2", "A3")

TOP_K = 3

MANIFEST_NAME = "run_manifest.json"
RANKING_NAME = "ranking.jsonl"
RESULTS_DIR = "results"


class RunIdentityMismatch(RuntimeError):
    pass


# ============================================================
# HELPERS
# ============================================================

class AlwaysMatch(RelationVerifier):

    """
    A3 / A4: every evidence sentence is accepted as the same relation.
    """

    def verify(self, masked_claim, evidence, anchor_kind):

        return RelationDecision(relation_match=True, label="always_match")


class StoredRanking:

    """
    Replays the stored ranker order for one item, in the format of
    CrossEncoderRanker.rank.
    """

    def __init__(self, pool, order, scores):

        self.rows = [
            {"evidence": pool[index], "score": score, "rank": rank}
            for rank, (index, score) in enumerate(zip(order, scores), start=1)
        ]

    def rank(self, claim, evidence_sentences):

        return [dict(row) for row in self.rows]


def _close(backend):

    close = getattr(backend, "close", None)

    if callable(close):
        close()


def load_items(items_path):

    data = Path(items_path).read_bytes()
    items = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]

    return items, hashlib.sha256(data).hexdigest()


def _completed(path, repair=True):

    """
    Rows already written to a JSONL file, by id. A truncated last line
    (from an interruption while writing) is ignored; with repair=True
    (the run, not the analysis) it is also removed from the file so
    that item is redone.
    """

    if not path.exists():
        return {}

    data = path.read_bytes()
    keep = len(data)

    if data and not data.endswith(b"\n"):
        keep = data.rfind(b"\n") + 1

    if repair and keep != len(data):
        with open(path, "r+b") as handle:
            handle.truncate(keep)

    rows = {}

    for line in data[:keep].decode("utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row

    return rows


def _append(handle, row):

    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _check_identity(out_dir, identity):

    path = out_dir / MANIFEST_NAME

    if not path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return

    stored = json.loads(path.read_text(encoding="utf-8"))
    changed = sorted(key for key in set(stored) | set(identity) if stored.get(key) != identity.get(key))

    if changed:
        raise RunIdentityMismatch(
            "the run identity changed since the first start (" + ", ".join(changed) + "); "
            "use a new output folder"
        )


# ============================================================
# STEPS
# ============================================================

def _run_ranking(items, out_dir, ranker_factory, progress):

    path = out_dir / RANKING_NAME
    done = _completed(path)
    todo = [item for item in items if item["id"] not in done]

    if todo:

        ranker = ranker_factory()

        try:
            with open(path, "a", encoding="utf-8", newline="\n") as handle:
                for count, item in enumerate(todo, start=1):
                    rows = ranker.rank(item["claim"], item["pool"])
                    position = {sentence: index for index, sentence in enumerate(item["pool"])}
                    row = {
                        "id": item["id"],
                        "order": [position[r["evidence"]] for r in rows],
                        "scores": [float(r["score"]) for r in rows],
                    }
                    _append(handle, row)
                    done[item["id"]] = row
                    progress("ranking", len(done), len(items))
        finally:
            _close(ranker)

    return done


def _predict(arm, item, ranking, model):

    """
    One prediction row for one item; exceptions become "error".
    """

    row = {"id": item["id"], "arm": arm}

    try:

        if arm == "A4":
            verifier = RAGVerifier(AlwaysMatch(), top_k=len(item["pool"]))
            result = verifier.verify(item["claim"], item["pool"])
            row.update(prediction=result.verdict, decision_stage=result.decision_stage)
            return row

        stored = ranking[item["id"]]
        ranker = StoredRanking(item["pool"], stored["order"], stored["scores"])

        if arm == "A2":
            top = [item["pool"][index] for index in stored["order"][:TOP_K]]
            raw = model.generate(build_prompt(item["claim"], top))
            row.update(prediction=extract_label(raw), raw_output=raw)
            return row

        relation = model if arm == "A1" else AlwaysMatch()
        result = RAGVerifier(relation, evidence_ranker=ranker, top_k=TOP_K).verify(item["claim"], item["pool"])
        row.update(prediction=result.verdict, decision_stage=result.decision_stage)

    except Exception as error:
        row.update(prediction="error", error_type=type(error).__name__)

    return row


def _run_arm(arm, items, out_dir, ranking, backends, progress):

    path = out_dir / RESULTS_DIR / f"{arm}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = _completed(path)
    todo = [item for item in items if item["id"] not in done]

    if not todo:
        return len(done)

    factory = {"A1": backends.get("relation"), "A2": backends.get("direct")}.get(arm)
    model = factory() if factory else None

    try:
        with open(path, "a", encoding="utf-8", newline="\n") as handle:
            for item in todo:
                _append(handle, _predict(arm, item, ranking, model))
                done[item["id"]] = True
                progress(arm, len(done), len(items))
    finally:
        if model is not None:
            _close(model)

    return len(done)


def _print_progress(step, done, total):

    if done == total or done % 25 == 0:
        print(f"{step}: {done}/{total}")


def run(items_path, out_dir, arms, backends, identity, progress=None, gpu_check=None):

    """
    Run the requested arms. Returns {arm: items written}.

    identity: fields that define the run (commit, revisions, prompt hash,
    max_new_tokens, library versions...); the items hash is added here.
    gpu_check: called once before the first GPU arm (A1 / A2).
    """

    unknown = sorted(set(arms) - set(ARMS))

    if unknown:
        raise ValueError(f"unknown arms: {unknown}")

    out_dir = Path(out_dir)
    progress = progress or _print_progress
    items, items_sha256 = load_items(items_path)

    _check_identity(out_dir, {**identity, "items_sha256": items_sha256})

    ranking = {}

    if any(arm in RANKED_ARMS for arm in arms):
        ranking = _run_ranking(items, out_dir, backends["ranker"], progress)

    written = {}
    checked = False

    for arm in ARM_ORDER:

        if arm not in arms:
            continue

        if arm in GPU_ARMS and not checked and gpu_check is not None:
            gpu_check()
            checked = True

        written[arm] = _run_arm(arm, items, out_dir, ranking, backends, progress)

    return written


def load_predictions(out_dir, arms=ARMS):

    """
    {arm: {id: prediction}} for the arms whose results file exists.
    """

    predictions = {}

    for arm in arms:
        path = Path(out_dir) / RESULTS_DIR / f"{arm}.jsonl"
        if path.exists():
            rows = _completed(path, repair=False)
            predictions[arm] = {item_id: row["prediction"] for item_id, row in rows.items()}

    return predictions
