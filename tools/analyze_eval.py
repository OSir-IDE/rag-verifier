"""
Descriptive analysis of a run (PREREGISTRATION_EVAL.md, amendment 3).

    python tools/analyze_eval.py data/holdout/items.jsonl --results data/holdout \
        --documents data/holdout/documents.json --out data/holdout/analysis

Reads items.jsonl, the results written by tools/run_eval.py and, for the
authors, only the organization field of documents.json (no document
text). Writes analysis.json and analysis.md into --out (never
overwriting) and prints only per-arm accuracies.
"""

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def authors_from(documents_path):

    entries = json.loads(Path(documents_path).read_text(encoding="utf-8-sig"))

    return {entry["doc_id"]: entry["organization"] for entry in entries}


def main(argv=None):

    sys.path.insert(0, str(ROOT))

    from evalgen.analysis import analyze, render_markdown
    from evalgen.run import load_items, load_predictions

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("items", help="items.jsonl")
    parser.add_argument("--results", required=True, help="the --out folder of tools/run_eval.py")
    parser.add_argument("--documents", required=True, help="documents.json of the items' documents")
    parser.add_argument("--out", required=True, help="folder for analysis.json and analysis.md")
    parser.add_argument("--bootstrap", type=int, default=10_000, help="cluster bootstrap samples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    out = Path(args.out)
    json_path, md_path = out / "analysis.json", out / "analysis.md"

    for path in (json_path, md_path):
        if path.exists():
            raise SystemExit(f"{path} already exists; use a new --out folder")

    items, _ = load_items(args.items)
    predictions = load_predictions(args.results)

    if not predictions:
        raise SystemExit(f"no results found in {Path(args.results) / 'results'}")

    report = analyze(items, predictions, authors_from(args.documents), args.bootstrap, args.seed)

    out.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(report["note"])

    for population, section in report["populations"].items():

        if section.get("qualitative_only") or not section.get("n"):
            print(f"{population}: n = {section['n']}" + (" (qualitative only)" if section.get("qualitative_only") else ""))
            continue

        for arm, measures in section["arms"].items():
            accuracy = measures["accuracy"]
            low, high = accuracy["wilson_95"]
            print(f"{population} {arm}: {accuracy['successes']}/{accuracy['n']} "
                  f"({100 * accuracy['rate']:.1f}%, Wilson 95% {100 * low:.1f}-{100 * high:.1f}%)")

    return 0


if __name__ == "__main__":

    sys.exit(main())
