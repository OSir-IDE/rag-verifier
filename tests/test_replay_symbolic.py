import json
import subprocess

import pytest

from tools.replay_symbolic import (
    DEFAULT_BASE_REF,
    ROOT,
    aggregate,
    discordant,
    load_implementations,
    load_records,
    main,
    replay,
)


def _base_ref_available():

    completed = subprocess.run(
        ["git", "cat-file", "-e", f"{DEFAULT_BASE_REF}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
    )

    return completed.returncode == 0


needs_base_ref = pytest.mark.skipif(
    not _base_ref_available(),
    reason=f"git ref {DEFAULT_BASE_REF} not available",
)


def _write_jsonl(path, records):

    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )

    return path


# ============================================================
# INPUT
# ============================================================

def test_load_records_defaults_id_to_line_number(tmp_path):

    path = _write_jsonl(tmp_path / "d.jsonl", [
        {"claim": "c", "evidence": "e", "relation_match": True},
    ])

    assert load_records(path)[0]["id"] == "1"


def test_load_records_accepts_utf8_bom(tmp_path):

    path = tmp_path / "d.jsonl"
    path.write_text(
        json.dumps({"claim": "c", "evidence": "e", "relation_match": False}),
        encoding="utf-8-sig",
    )

    assert load_records(path)[0]["relation_match"] is False


def test_load_records_requires_boolean_relation_match(tmp_path):

    path = _write_jsonl(tmp_path / "d.jsonl", [
        {"claim": "c", "evidence": "e", "relation_match": "yes"},
    ])

    with pytest.raises(ValueError):
        load_records(path)


# ============================================================
# AGGREGATION
# ============================================================

@pytest.mark.parametrize(
    "verdicts, expected",
    [
        (["entailment", "contradiction", "neutral"], "conflict"),
        (["neutral", "entailment"], "entailment"),
        (["contradiction", "neutral"], "contradiction"),
        (["neutral", "error:ValueError"], "neutral"),
    ],
)
def test_aggregate_mirrors_pipeline_rule(verdicts, expected):

    assert aggregate(verdicts) == expected


# ============================================================
# REPLAY
# ============================================================

@needs_base_ref
def test_replay_detects_known_differences():

    records = [
        {
            # Audit §6.4 bug 1: fixed in current, never in hardened.
            "id": "polarity",
            "claim": "The fused kernel was working.",
            "evidence": "The fused kernel was not working.",
            "relation_match": True,
        },
        {
            # Audit §6.4 bug 5: fixed in current only.
            "id": "date",
            "claim": "The agent scored 7 out of 10.",
            "evidence": "On 3/4/2025 the agent scored 7 out of 10.",
            "relation_match": True,
        },
        {
            "id": "same",
            "claim": "The overhead was exactly 72 KiB per shard.",
            "evidence": "The overhead was exactly 72 KiB per shard.",
            "relation_match": True,
        },
    ]

    rows, claim_rows = replay(records, load_implementations())
    by_id = {row["id"]: row["verdicts"] for row in rows}

    assert by_id["polarity"] == {
        "v0.1": "entailment",
        "current": "contradiction",
        "hardened": "contradiction",
    }
    assert by_id["date"] == {
        "v0.1": "entailment",
        "current": "entailment",
        "hardened": "neutral",
    }
    assert set(by_id["same"].values()) == {"entailment"}

    assert [row["id"] for row in discordant(rows, "v0.1", "current")] == ["polarity"]
    assert claim_rows == []


@needs_base_ref
def test_replay_aggregates_by_claim_id():

    records = [
        {
            "claim_id": "c1",
            "claim": "The overhead was exactly 72 KiB per shard.",
            "evidence": "The overhead was exactly 72 KiB per shard.",
            "relation_match": True,
        },
        {
            "claim_id": "c1",
            "claim": "The overhead was exactly 72 KiB per shard.",
            "evidence": "A second measurement reported 56 KiB per shard.",
            "relation_match": True,
        },
    ]

    _, claim_rows = replay(records, load_implementations())

    assert claim_rows == [{
        "claim_id": "c1",
        "verdicts": {
            "v0.1": "conflict",
            "current": "conflict",
            "hardened": "conflict",
        },
    }]


@needs_base_ref
def test_main_hides_text_by_default(tmp_path, capsys):

    path = _write_jsonl(tmp_path / "d.jsonl", [
        {
            "id": "polarity",
            "claim": "The fused kernel was working.",
            "evidence": "The fused kernel was not working.",
            "relation_match": True,
        },
    ])

    main([str(path)])
    output = capsys.readouterr().out

    assert "discordant v0.1 vs current: 1" in output
    assert "fused kernel" not in output

    main([str(path), "--show-text"])

    assert "fused kernel" in capsys.readouterr().out
