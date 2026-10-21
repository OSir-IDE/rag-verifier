"""
Feasibility pilot (PREREGISTRATION_EVAL.md §4.4), development only.

On the pilot documents (same criteria as the holdout, different
documents):

1. count candidate sentences per anchor kind, and why the other
   sentences are not candidates;
2. measure the yield per document after the automatic checks: for
   every candidate sentence, try each stratum independently with the
   generator's own construction; the yield is the number of sentences
   with at least one constructible stratum;
3. project n for the holdout and apply the preregistered rule.

Projection: each holdout document can give at most
max_per_document - reserve in-scope claims, where reserve is the
share of the separate strata (out of scope + paraphrased) per
holdout document, rounded up. Polarity takes only what is left and
reserves nothing. n_projected = mean usable yield per pilot
document × number of holdout documents.

Per-stratum projections are upper bounds (a sentence may allow
several strata but serves only one), so a stratum warning means a
certain shortage, not a possible one.

Preregistered rule (applied as written; it looks at the total only):

    n_projected >= 300            -> n = 300
    150 <= n_projected < 300      -> n = 150
    n_projected < 150             -> extend the document list once,
                                     then, if still < 150: not feasible
"""

import math
from collections import Counter

from .build import STRATA, GenerationConfig, constructible_strata, default_quotas
from .detector import sentence_candidate


def candidate_counts(documents):

    """
    Per document: Counter of candidate kinds ("in_scope/score", ...)
    and of non-candidate reasons ("not_candidate/no_quantity", ...).
    """

    counts = {}

    for document in documents:

        counter = Counter()

        for sentence in dict.fromkeys(document.sentences):
            candidate = sentence_candidate(sentence)
            if candidate.group is None:
                counter[f"not_candidate/{candidate.reason}"] += 1
            else:
                counter[f"{candidate.group}/{candidate.quantity.kind}"] += 1

        counts[document.doc_id] = counter

    return counts


def measure_yield(documents, seed=0, reasons=None, errors=None):

    """
    Per document, a Counter with, for group in (in_scope,
    out_of_scope):

        (group, "any")     sentences with at least one constructible stratum
        (group, stratum)   sentences that allow that stratum

    If given, `reasons` and `errors` (Counters) receive the reason of
    every failed (sentence, stratum) attempt and the operator errors.
    """

    # Quotas are not used by the construction itself.
    config = GenerationConfig(
        seed=seed,
        in_scope_quotas=default_quotas(0),
        out_of_scope_quotas=default_quotas(0),
    )

    yields = {document.doc_id: Counter() for document in documents}

    for group in ("in_scope", "out_of_scope"):

        for doc_id, sentences in constructible_strata(documents, config, group, reasons, errors).items():

            yields[doc_id][(group, "any")] = sum(1 for strata in sentences if strata)

            for stratum in STRATA:
                yields[doc_id][(group, stratum)] = sum(1 for strata in sentences if stratum in strata)

    return yields


def project(yields, n_holdout_documents, max_per_document=15,
            n_out_of_scope=50, n_paraphrase=50):

    """
    Projected in-scope n for the holdout, plus per-stratum and
    out-of-scope projections for the warnings.
    """

    reserve = math.ceil((n_out_of_scope + n_paraphrase) / n_holdout_documents)
    capacity = max(0, max_per_document - reserve)
    n_pilot = len(yields)

    usable = []
    strata = Counter()
    out_of_scope = 0

    for counter in yields.values():

        in_scope = counter[("in_scope", "any")]
        usable.append(min(in_scope, capacity))

        # Upper bound per stratum, scaled down like the total by the cap.
        share = min(1.0, capacity / in_scope) if in_scope else 0.0
        for stratum in STRATA:
            strata[stratum] += min(counter[("in_scope", stratum)], in_scope) * share

        out_of_scope += counter[("out_of_scope", "any")]

    per_document = sum(usable) / n_pilot if n_pilot else 0.0

    return {
        "n_pilot_documents": n_pilot,
        "n_holdout_documents": n_holdout_documents,
        "reserve_per_document": reserve,
        "in_scope_capacity_per_document": capacity,
        "usable_in_scope_per_pilot_document": per_document,
        "n_projected": per_document * n_holdout_documents,
        "strata_projected": {
            stratum: strata[stratum] / n_pilot * n_holdout_documents if n_pilot else 0.0
            for stratum in STRATA
        },
        "out_of_scope_projected": out_of_scope / n_pilot * n_holdout_documents if n_pilot else 0.0,
        "n_out_of_scope_required": n_out_of_scope,
    }


def decide(n_projected, extension_used=False):

    """
    The preregistered rule. Returns (n or None, decision).
    """

    if n_projected >= 300:
        return 300, "n = 300"

    if n_projected >= 150:
        return 150, "n = 150"

    if not extension_used:
        return None, "extend the document list once (same criteria, before seeing claims), then rerun the pilot"

    return None, "not feasible: the four numeric anchors are too rare in the chosen sources"


def warnings(projection, n):

    """
    Checks the preregistered rule does not make: strata balance and
    the out-of-scope stratum. They do not change the decision.
    """

    found = []

    if n is not None:
        for stratum, quota in default_quotas(n).items():
            projected = projection["strata_projected"][stratum]
            if projected < quota:
                found.append(f"stratum {stratum}: projected {projected:.1f} < quota {quota} for n = {n}")

    required = projection["n_out_of_scope_required"]

    if projection["out_of_scope_projected"] < required:
        found.append(
            f"out of scope: projected {projection['out_of_scope_projected']:.1f} < required {required}"
        )

    return found
