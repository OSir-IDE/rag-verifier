"""
Replay stored relation decisions through several symbolic
implementations and report where their verdicts differ.

Input: a JSONL file, one evidence decision per line:

    {"id": "...", "claim_id": "...", "claim": "...",
     "evidence": "...", "relation_match": true}

`relation_match` is the relation decision recorded when the
pipeline ran (QwenRelationVerifier's E_consistency_slot), so
no model is needed. `id` and `claim_id` are optional; with
`claim_id`, claim-level verdicts are also aggregated.

Implementations compared:

    v0.1      symbolic.py at the base ref (default e046cd1)
    current   symbolic.py in the working tree
    hardened  symbolic_hardened.py at the base ref

The output is descriptive: it counts discordant cases, it
does not score accuracy. Claim and evidence text is printed
only with --show-text.

Usage:

    python tools/replay_symbolic.py decisions.jsonl
"""

import argparse
import itertools
import json
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BASE_REF = "e046cd1"

IMPLEMENTATIONS = (
    "v0.1",
    "current",
    "hardened",
)


# ============================================================
# LOADING IMPLEMENTATIONS
# ============================================================

def _git_show(
    ref,
    path,
):

    return subprocess.run(
        ["git", "show", f"{ref}:{path}"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout


def _load_package_from_git(
    ref,
    alias,
):

    """
    Load parsing / symbolic / symbolic_hardened as they were
    at `ref`, under a private package name, without touching
    the working tree.
    """

    package = types.ModuleType(alias)
    package.__path__ = []
    sys.modules[alias] = package

    modules = {}

    # parsing first: symbolic imports it relatively.
    for name in ("parsing", "symbolic", "symbolic_hardened"):

        module = types.ModuleType(f"{alias}.{name}")
        module.__package__ = alias
        sys.modules[f"{alias}.{name}"] = module

        source = _git_show(ref, f"rag_verifier/{name}.py")
        exec(compile(source, f"{ref}:rag_verifier/{name}.py", "exec"), module.__dict__)

        modules[name] = module

    return modules


def load_implementations(
    base_ref=DEFAULT_BASE_REF,
):

    from rag_verifier import symbolic as current_symbolic

    base = _load_package_from_git(
        base_ref,
        "_replay_base",
    )

    return {
        "v0.1":
            base["symbolic"].symbolic_verdict,

        "current":
            current_symbolic.symbolic_verdict,

        "hardened":
            base["symbolic_hardened"].symbolic_verdict,
    }


# ============================================================
# INPUT
# ============================================================

def load_records(
    path,
):

    records = []

    # utf-8-sig: Windows tools often write a BOM.
    with open(path, encoding="utf-8-sig") as handle:

        for line_number, line in enumerate(handle, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            for field in ("claim", "evidence"):

                if not isinstance(record.get(field), str):
                    raise ValueError(
                        f"line {line_number}: '{field}' must be a string"
                    )

            if not isinstance(record.get("relation_match"), bool):
                raise ValueError(
                    f"line {line_number}: 'relation_match' must be true/false"
                )

            record.setdefault("id", str(line_number))
            records.append(record)

    return records


# ============================================================
# REPLAY
# ============================================================

def _run(
    verdict_fn,
    record,
):

    try:

        result = verdict_fn(
            claim=record["claim"],
            evidence=record["evidence"],
            relation_match=record["relation_match"],
        )

        return result["verdict"], result["decision_stage"]

    except Exception as error:

        return f"error:{type(error).__name__}", None


def aggregate(
    verdicts,
):

    """
    Claim-level verdict from per-evidence verdicts, with the
    same rule as RAGVerifier._aggregate (pipeline.py).
    """

    supports = "entailment" in verdicts
    contradictions = "contradiction" in verdicts

    if supports and contradictions:
        return "conflict"

    if supports:
        return "entailment"

    if contradictions:
        return "contradiction"

    return "neutral"


def replay(
    records,
    implementations,
):

    rows = []

    for index, record in enumerate(records, start=1):

        outcomes = {
            name: _run(verdict_fn, record)
            for name, verdict_fn in implementations.items()
        }

        rows.append({
            "id": record.get("id", str(index)),
            "claim_id": record.get("claim_id"),
            "claim": record["claim"],
            "evidence": record["evidence"],
            "verdicts": {name: verdict for name, (verdict, _) in outcomes.items()},
            "stages": {name: stage for name, (_, stage) in outcomes.items()},
        })

    claims = {}

    for row in rows:

        if row["claim_id"] is None:
            continue

        claims.setdefault(row["claim_id"], []).append(row)

    claim_rows = [
        {
            "claim_id": claim_id,
            "verdicts": {
                name: aggregate([row["verdicts"][name] for row in claim_group])
                for name in implementations
            },
        }
        for claim_id, claim_group in claims.items()
    ]

    return rows, claim_rows


def discordant(
    rows,
    a,
    b,
):

    return [
        row
        for row in rows
        if row["verdicts"][a] != row["verdicts"][b]
    ]


# ============================================================
# REPORT
# ============================================================

def _print_level(
    title,
    rows,
    names,
    key,
    show_text,
):

    print()
    print(f"== {title}: {len(rows)} rows ==")

    for name in names:
        counts = Counter(row["verdicts"][name] for row in rows)
        print(f"  {name:<9} {dict(sorted(counts.items()))}")

    print()

    for a, b in itertools.combinations(names, 2):
        print(f"  discordant {a} vs {b}: {len(discordant(rows, a, b))}")

    differing = [
        row
        for row in rows
        if len(set(row["verdicts"].values())) > 1
    ]

    if not differing:
        return

    print()
    print(f"  {key} | " + " | ".join(names))

    for row in differing:

        cells = []

        for name in names:
            stage = row.get("stages", {}).get(name)
            cells.append(row["verdicts"][name] + (f" ({stage})" if stage else ""))

        print(f"  {row[key]} | " + " | ".join(cells))

        if show_text and "claim" in row:
            print(f"      claim:    {row['claim']}")
            print(f"      evidence: {row['evidence']}")


def main(
    argv=None,
):

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("decisions", help="JSONL file of recorded relation decisions")
    parser.add_argument("--base-ref", default=DEFAULT_BASE_REF,
                        help="git ref for v0.1 and hardened (default: %(default)s)")
    parser.add_argument("--show-text", action="store_true",
                        help="print claim and evidence of discordant rows")
    args = parser.parse_args(argv)

    records = load_records(args.decisions)
    implementations = load_implementations(args.base_ref)
    rows, claim_rows = replay(records, implementations)

    _print_level("evidence level", rows, IMPLEMENTATIONS, "id", args.show_text)

    if claim_rows:
        _print_level("claim level", claim_rows, IMPLEMENTATIONS, "claim_id", False)


if __name__ == "__main__":

    sys.path.insert(0, str(ROOT))
    main()
