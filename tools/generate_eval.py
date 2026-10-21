"""
Generate an evaluation set (PREREGISTRATION_EVAL.md §8).

    python tools/generate_eval.py dev_docs --seed 1 --n-in-scope 150 --out runs/pilot

Writes items.jsonl and manifest.json into --out (which must not
already contain them) and prints only aggregate counts, never claim
or evidence text. Exit status 1 if a quota could not be met.
"""

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):

    sys.path.insert(0, str(ROOT))

    from evalgen.build import GenerationConfig, default_quotas, generate, write_outputs
    from evalgen.documents import check_selection_criteria, load_documents

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("docs", help="document folder with documents.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-in-scope", type=int, required=True)
    parser.add_argument("--n-out-of-scope", type=int, default=50)
    parser.add_argument("--max-per-document", type=int, default=15)
    parser.add_argument("--out", required=True, help="output folder")
    args = parser.parse_args(argv)

    documents = load_documents(args.docs)

    for problem in check_selection_criteria(documents):
        print(f"selection criteria: {problem}")

    config = GenerationConfig(
        seed=args.seed,
        in_scope_quotas=default_quotas(args.n_in_scope),
        out_of_scope_quotas=default_quotas(args.n_out_of_scope),
        max_per_document=args.max_per_document,
    )

    items, report = generate(documents, config)
    manifest = write_outputs(items, report, documents, config, args.out)

    print(f"documents: {len(documents)}")
    print(f"items: {manifest['items']['count']}  sha256 {manifest['items']['sha256']}")

    for group, counts in manifest["produced"].items():
        print(f"  {group:<13} {counts}")

    print(f"exclusions: {manifest['exclusions']}")

    shortfall = {group: missing for group, missing in manifest["shortfall"].items() if missing}

    if shortfall:
        print(f"SHORTFALL: {shortfall}")
        return 1

    return 0


if __name__ == "__main__":

    sys.exit(main())
