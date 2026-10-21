import json

import pytest

from evalgen.build import GenerationConfig, build, default_quotas
from evalgen.run import (
    ARMS,
    RunIdentityMismatch,
    load_items,
    load_predictions,
    run,
)
from rag_verifier.relation import RelationDecision, RelationVerifier


IDENTITY = {"commit": "abc123", "revisions": {"qwen": "rev-q", "ranker": "rev-r"}, "max_new_tokens": 32}


# ============================================================
# FAKE BACKENDS
# ============================================================

class Tracker:

    """
    Counts model loads and how many models are open at the same time.
    """

    def __init__(self):

        self.loads = {}
        self.open = 0
        self.max_open = 0
        self.calls = {}

    def opened(self, name):

        self.loads[name] = self.loads.get(name, 0) + 1
        self.open += 1
        self.max_open = max(self.max_open, self.open)

    def closed(self):

        self.open -= 1

    def called(self, name):

        self.calls[name] = self.calls.get(name, 0) + 1


class FakeRanker:

    """Scores by word overlap with the claim (deterministic)."""

    def __init__(self, tracker):

        self.tracker = tracker
        tracker.opened("ranker")

    def rank(self, claim, evidence_sentences):

        self.tracker.called("ranker")
        words = set(claim.lower().split())
        rows = [
            {"evidence": e, "score": float(len(words & set(e.lower().split())))}
            for e in evidence_sentences
        ]
        rows.sort(key=lambda r: (-r["score"], evidence_sentences.index(r["evidence"])))
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank
        return rows

    def close(self):

        self.tracker.closed()


class FakeRelation(RelationVerifier):

    """Same relation when the first three words match."""

    def __init__(self, tracker, seen):

        self.tracker = tracker
        self.seen = seen
        tracker.opened("relation")

    def verify(self, masked_claim, evidence, anchor_kind):

        self.tracker.called("relation")
        self.seen.append(evidence)
        match = masked_claim.split()[:3] == evidence.split()[:3]
        return RelationDecision(relation_match=match, label="fake")

    def close(self):

        self.tracker.closed()


class FakeDirect:

    """Echoes a label; garbage or an exception for some prompts."""

    def __init__(self, tracker, fail_on=None):

        self.tracker = tracker
        self.fail_on = fail_on
        tracker.opened("direct")

    def generate(self, prompt):

        self.tracker.called("direct")
        if self.fail_on and self.fail_on in prompt:
            raise RuntimeError("generation failed for " + prompt)
        if "KiB" in prompt:
            return "I think the answer is entailment."      # unparseable
        return "LABEL: neutral"

    def close(self):

        self.tracker.closed()


def _backends(tracker, seen=None, fail_on=None):

    seen = [] if seen is None else seen

    return {
        "ranker": lambda: FakeRanker(tracker),
        "relation": lambda: FakeRelation(tracker, seen),
        "direct": lambda: FakeDirect(tracker, fail_on),
    }


@pytest.fixture
def items_path(docs_folder, tmp_path):

    config = GenerationConfig(seed=7, in_scope_quotas=default_quotas(20), out_of_scope_quotas=default_quotas(10))
    build(docs_folder, config, tmp_path / "set")

    return tmp_path / "set" / "items.jsonl"


def _rows(out_dir, arm):

    return [json.loads(line) for line in (out_dir / "results" / f"{arm}.jsonl").read_text(encoding="utf-8").splitlines()]


# ============================================================
# ALL ARMS
# ============================================================

def test_all_arms_write_one_row_per_item(items_path, tmp_path):

    tracker = Tracker()
    out = tmp_path / "run"
    items, _ = load_items(items_path)

    written = run(items_path, out, ARMS, _backends(tracker), IDENTITY, progress=lambda *a: None)

    assert written == {arm: len(items) for arm in ARMS}

    for arm in ARMS:
        rows = _rows(out, arm)
        assert sorted(r["id"] for r in rows) == sorted(i["id"] for i in items)
        assert all(r["prediction"] in ("entailment", "contradiction", "conflict", "neutral",
                                       "unparseable", "error") for r in rows)

    a2 = _rows(out, "A2")
    assert all("raw_output" in r for r in a2)
    assert {r["prediction"] for r in a2} <= {"neutral", "unparseable"}
    assert any(r["prediction"] == "unparseable" for r in a2)
    assert all("decision_stage" in r for r in _rows(out, "A1"))

    ranking = [json.loads(line) for line in (out / "ranking.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(sorted(r["order"]) == [0, 1, 2, 3, 4] for r in ranking)
    assert all("claim" not in r and "pool" not in r for r in ranking)


def test_one_model_at_a_time_and_two_separate_qwen_loads(items_path, tmp_path):

    tracker = Tracker()

    run(items_path, tmp_path / "run", ARMS, _backends(tracker), IDENTITY, progress=lambda *a: None)

    assert tracker.max_open == 1
    assert tracker.open == 0
    assert tracker.loads == {"ranker": 1, "relation": 1, "direct": 1}


def test_ranker_runs_once_and_a1_sees_only_the_top_three(items_path, tmp_path):

    tracker = Tracker()
    seen = []
    items, _ = load_items(items_path)

    run(items_path, tmp_path / "run", ["A1"], _backends(tracker, seen), IDENTITY, progress=lambda *a: None)

    ranking = {
        json.loads(line)["id"]: json.loads(line)
        for line in (tmp_path / "run" / "ranking.jsonl").read_text(encoding="utf-8").splitlines()
    }
    top3 = {
        sentence
        for item in items
        for sentence in (item["pool"][i] for i in ranking[item["id"]]["order"][:3])
    }

    assert tracker.calls["ranker"] == len(items)
    assert seen and set(seen) <= top3


def test_a4_needs_no_model(items_path, tmp_path):

    tracker = Tracker()

    run(items_path, tmp_path / "run", ["A4"], _backends(tracker), IDENTITY, progress=lambda *a: None)

    assert tracker.loads == {}
    assert not (tmp_path / "run" / "ranking.jsonl").exists()


def test_gpu_check_only_before_gpu_arms(items_path, tmp_path):

    checks = []

    run(items_path, tmp_path / "a", ["A3", "A4"], _backends(Tracker()), IDENTITY,
        progress=lambda *a: None, gpu_check=lambda: checks.append("cpu"))
    run(items_path, tmp_path / "b", ["A1", "A2"], _backends(Tracker()), IDENTITY,
        progress=lambda *a: None, gpu_check=lambda: checks.append("gpu"))

    assert checks == ["gpu"]


def test_exception_on_one_item_becomes_error(items_path, tmp_path):

    items, _ = load_items(items_path)
    target = items[0]["claim"]

    run(items_path, tmp_path / "run", ["A2"], _backends(Tracker(), fail_on=target), IDENTITY,
        progress=lambda *a: None)

    rows = {r["id"]: r for r in _rows(tmp_path / "run", "A2")}
    failed = [r for r in rows.values() if r["prediction"] == "error"]

    assert failed and all(r["error_type"] == "RuntimeError" for r in failed)
    # The exception message (which contains the prompt) is not stored.
    assert target not in json.dumps(failed)
    assert len(rows) == len(items)


# ============================================================
# RESUME
# ============================================================

class Interrupt(Exception):
    pass


def test_resume_after_interruption_without_duplicates(items_path, tmp_path):

    out = tmp_path / "run"
    items, _ = load_items(items_path)
    first = Tracker()

    def stop_after_five(step, done, total):
        if step == "A1" and done == 5:
            raise Interrupt

    with pytest.raises(Interrupt):
        run(items_path, out, ["A1"], _backends(first), IDENTITY, progress=stop_after_five)

    assert first.open == 0                      # the model was closed anyway
    assert len(_rows(out, "A1")) == 5

    second = Tracker()
    run(items_path, out, ["A1"], _backends(second), IDENTITY, progress=lambda *a: None)

    rows = _rows(out, "A1")
    assert sorted(r["id"] for r in rows) == sorted(i["id"] for i in items)
    assert len(rows) == len(items)
    assert "ranker" not in second.loads         # ranking was complete


def test_truncated_last_line_is_redone(items_path, tmp_path):

    out = tmp_path / "run"
    items, _ = load_items(items_path)
    run(items_path, out, ["A4"], _backends(Tracker()), IDENTITY, progress=lambda *a: None)

    path = out / "results" / "A4.jsonl"
    data = path.read_bytes()
    path.write_bytes(data[: len(data) - 10])     # cut the last line

    assert len(load_predictions(out)["A4"]) == len(items) - 1   # analysis read: no repair
    assert path.read_bytes() == data[: len(data) - 10]

    run(items_path, out, ["A4"], _backends(Tracker()), IDENTITY, progress=lambda *a: None)

    assert len(_rows(out, "A4")) == len(items)
    assert path.read_bytes().endswith(b"\n")


@pytest.mark.parametrize("change", ["identity", "items"])
def test_changed_run_identity_is_refused(items_path, tmp_path, change):

    out = tmp_path / "run"
    run(items_path, out, ["A4"], _backends(Tracker()), IDENTITY, progress=lambda *a: None)

    identity = dict(IDENTITY)

    if change == "identity":
        identity["revisions"] = {"qwen": "other", "ranker": "rev-r"}
    else:
        items_path.write_bytes(items_path.read_bytes() + b"\n")   # different bytes

    with pytest.raises(RunIdentityMismatch, match="items_sha256" if change == "items" else "revisions"):
        run(items_path, out, ["A4"], _backends(Tracker()), identity, progress=lambda *a: None)


def test_unknown_arm_is_rejected(items_path, tmp_path):

    with pytest.raises(ValueError, match="unknown arms"):
        run(items_path, tmp_path / "run", ["A5"], _backends(Tracker()), IDENTITY)


# ============================================================
# OUTPUT
# ============================================================

def test_default_progress_prints_counts_only(items_path, tmp_path, capsys):

    items, _ = load_items(items_path)

    run(items_path, tmp_path / "run", ["A3", "A4"], _backends(Tracker()), IDENTITY)

    output = capsys.readouterr().out

    assert f"A4: {len(items)}/{len(items)}" in output
    for item in items:
        assert item["claim"] not in output


def test_predictions_feed_the_analysis(items_path, tmp_path):

    from evalgen.analysis import analyze

    out = tmp_path / "run"
    items, _ = load_items(items_path)
    run(items_path, out, ARMS, _backends(Tracker()), IDENTITY, progress=lambda *a: None)

    report = analyze(items, load_predictions(out), {}, bootstrap_samples=50)

    assert report["arms"] == ["A1", "A2", "A3", "A4"]
    assert report["populations"]["in_scope"]["n"] == 20
