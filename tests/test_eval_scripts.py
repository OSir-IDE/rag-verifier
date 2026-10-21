import hashlib
import json

import pytest

from evalgen.build import GenerationConfig, build, default_quotas
from evalgen.direct_prompt import DIRECT_PROMPT
from evalgen.run import load_items
from rag_verifier import config
from rag_verifier.relation import RelationDecision, RelationVerifier
from tools.analyze_eval import main as analyze_main
from tools.run_eval import main as run_main
from tools.run_eval import run_identity


# ============================================================
# FAKES
# ============================================================

class Ranker:

    def rank(self, claim, evidence_sentences):

        return [{"evidence": e, "score": float(-i), "rank": i} for i, e in enumerate(evidence_sentences, start=1)]


class Relation(RelationVerifier):

    def verify(self, masked_claim, evidence, anchor_kind):

        return RelationDecision(relation_match=True, label="fake")


class Direct:

    def generate(self, prompt):

        return "LABEL: contradiction"


BACKENDS = {"ranker": Ranker, "relation": Relation, "direct": Direct}


@pytest.fixture
def generated(docs_folder, tmp_path):

    build(docs_folder, GenerationConfig(5, default_quotas(20), default_quotas(10)), tmp_path / "set")

    return tmp_path / "set" / "items.jsonl", docs_folder / "documents.json"


# ============================================================
# run_eval.py
# ============================================================

def test_run_identity():

    identity = run_identity()

    assert identity["models"]["qwen"] == {"model": config.QWEN_MODEL, "revision": config.QWEN_REVISION}
    assert identity["models"]["ranker"] == {"model": config.RANKER_MODEL, "revision": config.RANKER_REVISION}
    assert identity["direct_prompt_sha256"] == hashlib.sha256(DIRECT_PROMPT.encode("utf-8")).hexdigest()
    assert identity["max_new_tokens"] == 32
    assert identity["top_k"] == 3
    assert "torch" in identity["libraries"]


def test_gpu_arms_need_gpu_ok(generated, tmp_path, capsys):

    items, _ = generated

    with pytest.raises(SystemExit) as stopped:
        run_main([str(items), "--out", str(tmp_path / "run"), "--arms", "A1"], backends=BACKENDS)

    assert stopped.value.code == 2
    assert "--gpu-ok" in capsys.readouterr().err
    assert not (tmp_path / "run" / "results").exists()


def test_run_eval_writes_results_and_a_session_log(generated, tmp_path, capsys):

    items, _ = generated
    out = tmp_path / "run"
    checks = []

    status = run_main(
        [str(items), "--out", str(out), "--gpu-ok"],
        backends=BACKENDS,
        gpu_check=lambda: checks.append(1) or "Fake GPU",
    )

    output = capsys.readouterr().out
    loaded, _ = load_items(items)

    assert status == 0
    assert checks == [1]
    for arm in ("A1", "A2", "A3", "A4"):
        assert (out / "results" / f"{arm}.jsonl").exists()
        assert f"{arm}: {len(loaded)} items written" in output

    session = json.loads((out / "run_sessions.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert session["gpu"] == "Fake GPU"
    assert session["arms"] == ["A1", "A2", "A3", "A4"]

    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["max_new_tokens"] == 32
    assert "gpu" not in manifest              # hardware is logged per session, not part of the identity

    for item in loaded:
        assert item["claim"] not in output


def test_cpu_arms_then_gpu_arms_in_the_same_folder(generated, tmp_path):

    items, _ = generated
    out = tmp_path / "run"

    run_main([str(items), "--out", str(out), "--arms", "A3", "A4"], backends=BACKENDS)
    run_main([str(items), "--out", str(out), "--arms", "A1", "A2", "--gpu-ok"],
             backends=BACKENDS, gpu_check=lambda: "Fake GPU")

    sessions = (out / "run_sessions.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(s)["gpu"] for s in sessions] == [None, "Fake GPU"]


# ============================================================
# analyze_eval.py
# ============================================================

def test_analyze_eval_end_to_end(generated, tmp_path, capsys):

    items, documents = generated
    out = tmp_path / "run"
    run_main([str(items), "--out", str(out), "--gpu-ok"], backends=BACKENDS, gpu_check=lambda: "Fake GPU")
    capsys.readouterr()

    status = analyze_main([
        str(items), "--results", str(out), "--documents", str(documents),
        "--out", str(tmp_path / "analysis"), "--bootstrap", "100",
    ])

    output = capsys.readouterr().out
    report = json.loads((tmp_path / "analysis" / "analysis.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "analysis" / "analysis.md").read_text(encoding="utf-8")

    assert status == 0
    assert report["arms"] == ["A1", "A2", "A3", "A4"]
    assert set(report["populations"]["in_scope"]["arms"]["A1"]["by_author"]) == {"org-0", "org-1", "org-2"}
    assert "Descriptive analysis" in output
    assert "in_scope A2: " in output
    assert "Wilson 95%" in output

    loaded, _ = load_items(items)
    for item in loaded:
        assert item["claim"] not in output
        assert item["claim"] not in markdown


def test_analyze_eval_refuses_to_overwrite(generated, tmp_path):

    items, documents = generated
    out = tmp_path / "run"
    run_main([str(items), "--out", str(out), "--arms", "A4"], backends=BACKENDS)
    arguments = [str(items), "--results", str(out), "--documents", str(documents),
                 "--out", str(tmp_path / "analysis"), "--bootstrap", "10"]

    analyze_main(arguments)

    with pytest.raises(SystemExit, match="already exists"):
        analyze_main(arguments)


def test_analyze_eval_needs_results(generated, tmp_path):

    items, documents = generated

    with pytest.raises(SystemExit, match="no results"):
        analyze_main([str(items), "--results", str(tmp_path / "empty"), "--documents", str(documents),
                      "--out", str(tmp_path / "analysis")])
