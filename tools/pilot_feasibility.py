"""
Feasibility pilot (PREREGISTRATION_EVAL.md §4.4) on development documents.

    python tools/pilot_feasibility.py dev_docs --holdout-documents 25

Counts candidate sentences per anchor kind, measures the yield per
document after the automatic checks, projects n for a holdout list of
--holdout-documents documents and applies the preregistered rule.
The holdout list itself is never read: only its size is needed.
Prints aggregate counts only; --json also saves them.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):

    sys.path.insert(0, str(ROOT))

    from evalgen.documents import check_selection_criteria, load_documents
    from evalgen.pilot import candidate_counts, decide, measure_yield, project, warnings

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("docs", help="pilot document folder with documents.json")
    parser.add_argument("--holdout-documents", type=int, required=True,
                        help="number of documents in the holdout list")
    parser.add_argument("--max-per-document", type=int, default=15)
    parser.add_argument("--n-out-of-scope", type=int, default=50)
    parser.add_argument("--n-paraphrase", type=int, default=50)
    parser.add_argument("--extension-used", action="store_true",
                        help="the holdout list was already extended once (§4.4 step 3)")
    parser.add_argument("--exclude-organizations", nargs="+", default=[], metavar="ORG",
                        help="leave out documents whose documents.json organization is one of these")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="also write the report to this file")
    args = parser.parse_args(argv)

    all_documents = load_documents(args.docs)
    excluded_organizations = set(args.exclude_organizations)

    for organization in sorted(excluded_organizations - {d.organization for d in all_documents}):
        print(f"warning: organization not in documents.json: {organization}")

    documents = [d for d in all_documents if d.organization not in excluded_organizations]
    excluded = [d for d in all_documents if d.organization in excluded_organizations]

    print(f"documents in the calculation: {len(documents)} (excluded: {len(excluded)})")
    for document in documents:
        print(f"  {document.doc_id} ({document.organization})")
    if excluded:
        print("excluded: " + ", ".join(f"{d.doc_id} ({d.organization})" for d in excluded))

    for problem in check_selection_criteria(documents):
        print(f"selection criteria: {problem}")

    counts = candidate_counts(documents)
    reasons = Counter()
    errors = Counter()
    yields = measure_yield(documents, seed=args.seed, reasons=reasons, errors=errors)
    projection = project(
        yields,
        args.holdout_documents,
        max_per_document=args.max_per_document,
        n_out_of_scope=args.n_out_of_scope,
        n_paraphrase=args.n_paraphrase,
    )
    n, decision = decide(projection["n_projected"], args.extension_used)
    found = warnings(projection, n)

    totals = sum(counts.values(), Counter())

    print("candidate sentences per kind (documents in the calculation):")
    for key, value in sorted(totals.items()):
        print(f"  {key:<45} {value}")

    print("in-scope yield per document (after automatic checks, no cap):")
    for doc_id, counter in sorted(yields.items()):
        print(f"  {doc_id:<30} {counter[('in_scope', 'any')]}")

    print("exclusion reasons (failed sentence x stratum attempts, in and out of scope):")
    for reason, count in sorted(reasons.items()):
        print(f"  {reason:<45} {count}")

    if errors:
        print(f"operator errors: {dict(sorted(errors.items()))}")

    print(
        f"projection: reserve {projection['reserve_per_document']}/document, "
        f"capacity {projection['in_scope_capacity_per_document']}/document, "
        f"usable {projection['usable_in_scope_per_pilot_document']:.2f}/pilot document, "
        f"n_projected {projection['n_projected']:.1f} "
        f"for {args.holdout_documents} holdout documents"
    )
    print(f"DECISION (preregistered rule): {decision}")

    for warning in found:
        print(f"warning: {warning}")

    if args.json:
        report = {
            "excluded_organizations": sorted(excluded_organizations),
            "included_documents": [d.doc_id for d in documents],
            "excluded_documents": [d.doc_id for d in excluded],
            "candidate_counts": {doc_id: dict(sorted(c.items())) for doc_id, c in sorted(counts.items())},
            "candidate_totals": dict(sorted(totals.items())),
            "yield": {
                doc_id: {f"{group}/{stratum}": c for (group, stratum), c in sorted(counter.items())}
                for doc_id, counter in sorted(yields.items())
            },
            "exclusion_reasons": dict(sorted(reasons.items())),
            "operator_errors": dict(sorted(errors.items())),
            "projection": projection,
            "extension_used": args.extension_used,
            "decision": {"n": n, "text": decision},
            "warnings": found,
        }
        Path(args.json).write_text(
            json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )

    return 0


if __name__ == "__main__":

    sys.exit(main())
