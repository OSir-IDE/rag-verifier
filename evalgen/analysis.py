"""
Descriptive analysis of the evaluation (PREREGISTRATION_EVAL.md,
amendment 3): no confirmatory test, no "better than".

Input:
    items         dicts from items.jsonl (id, doc_id, gruppo, strato,
                  tipo_ancora, etichetta, parafrasi_di)
    predictions   {arm: {item id: predicted label}}; a prediction is
                  one of LABELS, "unparseable" or "error"
    authors       {doc_id: organization}

Everything that is not the gold label counts as wrong: unparseable,
error and missing predictions included; their numbers are reported.
The report never contains claim or evidence text.
"""

import math
import random
from collections import Counter


LABELS = ("entailment", "contradiction", "conflict", "neutral")
OTHER_OUTCOMES = ("unparseable", "error", "missing")
DECISIVE = ("entailment", "contradiction", "conflict")

POPULATIONS = ("in_scope", "out_of_scope", "paraphrased", "polarity")

# Amendment 3, point 6.
MIN_PARAPHRASED = 20

Z_95 = 1.959963984540054

DESCRIPTIVE_NOTE = (
    "Descriptive analysis (PREREGISTRATION_EVAL.md, amendment 3: deviation from §4.4). "
    "No confirmatory test; McNemar p-values and cluster-bootstrap intervals are descriptive only."
)


# ============================================================
# STATISTICS
# ============================================================

def wilson_interval(successes, n, z=Z_95):

    """
    Wilson score interval for a proportion; (None, None) when n = 0.
    """

    if n == 0:
        return None, None

    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator

    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b, c):

    """
    Two-sided exact McNemar p-value from the discordant counts.
    Reported as a description only.
    """

    n = b + c

    if n == 0:
        return 1.0

    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n

    return min(1.0, 2 * tail)


def _proportion(successes, n):

    low, high = wilson_interval(successes, n)

    return {
        "n": n,
        "successes": successes,
        "rate": successes / n if n else None,
        "wilson_95": [low, high],
    }


# ============================================================
# PER-ARM MEASURES
# ============================================================

def _outcome(predictions, item_id):

    predicted = predictions.get(item_id, "missing")

    # Anything that is neither a label nor a known outcome is an error.
    return predicted if predicted in LABELS or predicted in OTHER_OUTCOMES else "error"


def _three_labels(label):

    return "contradiction" if label == "conflict" else label


def accuracy(items, predictions, three_labels=False):

    correct = 0

    for item in items:
        gold = item["etichetta"]
        predicted = _outcome(predictions, item["id"])
        if three_labels:
            gold, predicted = _three_labels(gold), _three_labels(predicted)
        correct += predicted == gold

    return _proportion(correct, len(items))


def confusion_matrix(items, predictions):

    """
    {gold: {predicted: count}} with the four labels as rows and the
    labels plus unparseable / error / missing as columns.
    """

    columns = LABELS + OTHER_OUTCOMES
    matrix = {gold: {column: 0 for column in columns} for gold in LABELS}

    for item in items:
        matrix[item["etichetta"]][_outcome(predictions, item["id"])] += 1

    return matrix


def per_class(matrix):

    """
    Precision and recall per label, from a confusion matrix.
    """

    result = {}

    for label in LABELS:
        true_positive = matrix[label][label]
        predicted = sum(matrix[gold][label] for gold in LABELS)
        actual = sum(matrix[label].values())
        result[label] = {
            "precision": true_positive / predicted if predicted else None,
            "recall": true_positive / actual if actual else None,
            "support": actual,
        }

    return result


def other_outcomes(items, predictions):

    counts = Counter(_outcome(predictions, item["id"]) for item in items)

    return {outcome: counts[outcome] for outcome in OTHER_OUTCOMES}


def decisive_on_neutral(items, predictions):

    """
    Former H4: among items whose label is neutral, the share predicted
    entailment, contradiction or conflict.
    """

    neutral = [item for item in items if item["etichetta"] == "neutral"]
    decisive = sum(_outcome(predictions, item["id"]) in DECISIVE for item in neutral)

    return _proportion(decisive, len(neutral))


def by_group(items, predictions, key):

    groups = {}

    for item in items:
        groups.setdefault(key(item), []).append(item)

    return {
        str(name): accuracy(group, predictions)
        for name, group in sorted(groups.items(), key=lambda pair: str(pair[0]))
    }


# ============================================================
# PAIRS OF ARMS
# ============================================================

def discordance(items, predictions_a, predictions_b):

    counts = Counter()

    for item in items:
        a = _outcome(predictions_a, item["id"]) == item["etichetta"]
        b = _outcome(predictions_b, item["id"]) == item["etichetta"]
        counts[(a, b)] += 1

    only_a, only_b = counts[(True, False)], counts[(False, True)]

    return {
        "both_correct": counts[(True, True)],
        "both_wrong": counts[(False, False)],
        "only_first_correct": only_a,
        "only_second_correct": only_b,
        "mcnemar_exact_p_descriptive": mcnemar_exact(only_a, only_b),
    }


def cluster_bootstrap(items, predictions, arms, samples=10_000, seed=0):

    """
    Percentile 95% intervals, resampling documents with replacement:
    accuracy per arm and accuracy difference per pair (first - second).
    Descriptive only.
    """

    documents = sorted({item["doc_id"] for item in items})
    by_document = {doc_id: [] for doc_id in documents}

    for item in items:
        by_document[item["doc_id"]].append(item)

    correct = {
        arm: {
            doc_id: (
                sum(_outcome(predictions[arm], item["id"]) == item["etichetta"] for item in group),
                len(group),
            )
            for doc_id, group in by_document.items()
        }
        for arm in arms
    }

    rng = random.Random(seed)
    draws = {arm: [] for arm in arms}

    for _ in range(samples if documents else 0):

        sample = [rng.choice(documents) for _ in documents]

        for arm in arms:
            right = sum(correct[arm][doc_id][0] for doc_id in sample)
            total = sum(correct[arm][doc_id][1] for doc_id in sample)
            draws[arm].append(right / total if total else 0.0)

    def interval(values):
        if not values:
            return [None, None]
        ordered = sorted(values)
        return [ordered[int(0.025 * (len(ordered) - 1))], ordered[int(0.975 * (len(ordered) - 1))]]

    pairs = {}

    for i, first in enumerate(arms):
        for second in arms[i + 1:]:
            pairs[f"{first} - {second}"] = interval(
                [a - b for a, b in zip(draws[first], draws[second])]
            )

    return {
        "samples": samples,
        "seed": seed,
        "documents": len(documents),
        "accuracy_95": {arm: interval(draws[arm]) for arm in arms},
        "difference_95": pairs,
    }


# ============================================================
# REPORT
# ============================================================

def _references(items):

    gold = Counter(item["etichetta"] for item in items)
    n = len(items)
    majority = gold.most_common(1)[0] if gold else (None, 0)

    return {
        "majority_class": {"label": majority[0], **_proportion(majority[1], n)},
        "always_neutral": _proportion(gold["neutral"], n),
    }


def _population_report(items, predictions, authors, arms, bootstrap_samples, seed):

    arms_report = {}

    for arm in arms:
        matrix = confusion_matrix(items, predictions[arm])
        arms_report[arm] = {
            "accuracy": accuracy(items, predictions[arm]),
            "accuracy_three_labels_descriptive": accuracy(items, predictions[arm], three_labels=True),
            "confusion_matrix": matrix,
            "per_class": per_class(matrix),
            "other_outcomes": other_outcomes(items, predictions[arm]),
            "decisive_on_neutral": decisive_on_neutral(items, predictions[arm]),
            "by_stratum": by_group(items, predictions[arm], lambda item: item["strato"]),
            "by_anchor_kind": by_group(items, predictions[arm], lambda item: item["tipo_ancora"]),
            "by_author": by_group(items, predictions[arm], lambda item: authors.get(item["doc_id"], "unknown")),
        }

    pairs = {
        f"{first} vs {second}": discordance(items, predictions[first], predictions[second])
        for i, first in enumerate(arms)
        for second in arms[i + 1:]
    }

    return {
        "n": len(items),
        "gold_labels": dict(sorted(Counter(item["etichetta"] for item in items).items())),
        "references": _references(items),
        "arms": arms_report,
        "pairs": pairs,
        "cluster_bootstrap_descriptive": cluster_bootstrap(items, predictions, arms, bootstrap_samples, seed),
    }


def _paraphrase_comparison(paraphrased, by_id, predictions, arms):

    """
    Correctness of each paraphrased item against its original, per arm.
    """

    result = {}

    for arm in arms:
        counts = Counter()
        for item in paraphrased:
            original = by_id.get(item["parafrasi_di"])
            if original is None:
                continue
            counts[(
                _outcome(predictions[arm], original["id"]) == original["etichetta"],
                _outcome(predictions[arm], item["id"]) == item["etichetta"],
            )] += 1
        result[arm] = {
            "both_correct": counts[(True, True)],
            "original_only_correct": counts[(True, False)],
            "paraphrase_only_correct": counts[(False, True)],
            "both_wrong": counts[(False, False)],
        }

    return result


def analyze(items, predictions, authors, bootstrap_samples=10_000, seed=0):

    """
    The full descriptive report, as a JSON-serialisable dict.
    """

    arms = sorted(predictions)
    by_id = {item["id"]: item for item in items}
    report = {"note": DESCRIPTIVE_NOTE, "arms": arms, "populations": {}}

    for population in POPULATIONS:

        members = [item for item in items if item["gruppo"] == population]

        if population == "paraphrased" and len(members) < MIN_PARAPHRASED:
            report["populations"][population] = {
                "n": len(members),
                "qualitative_only": True,
                "reason": f"fewer than {MIN_PARAPHRASED} accepted paraphrases (amendment 3, point 6)",
            }
            continue

        section = _population_report(members, predictions, authors, arms, bootstrap_samples, seed)

        if population == "paraphrased":
            section["paraphrase_vs_original"] = _paraphrase_comparison(members, by_id, predictions, arms)

        report["populations"][population] = section

    return report


# ============================================================
# MARKDOWN
# ============================================================

def _percent(value):

    return "–" if value is None else f"{100 * value:.1f}%"


def _accuracy_cell(measure):

    low, high = measure["wilson_95"]

    if measure["n"] == 0:
        return "– (n = 0)"

    return f"{_percent(measure['rate'])} [{_percent(low)}, {_percent(high)}] ({measure['successes']}/{measure['n']})"


def render_markdown(report):

    """
    Aggregate tables only, in neutral descriptive wording.
    """

    lines = ["# Evaluation report", "", report["note"], ""]

    for population, section in report["populations"].items():

        lines += [f"## {population}", ""]

        if section.get("qualitative_only"):
            lines += [f"n = {section['n']}: {section['reason']}.", ""]
            continue

        lines += [f"n = {section['n']}; gold labels: {section['gold_labels']}", ""]

        if section["n"] == 0:
            continue

        references = section["references"]
        lines += [
            "| Arm | Accuracy (4 labels) [Wilson 95%] | 3 labels (descriptive) | unparseable | error | missing |",
            "|---|---|---|---|---|---|",
        ]

        for arm, measures in section["arms"].items():
            other = measures["other_outcomes"]
            lines.append(
                f"| {arm} | {_accuracy_cell(measures['accuracy'])} | "
                f"{_accuracy_cell(measures['accuracy_three_labels_descriptive'])} | "
                f"{other['unparseable']} | {other['error']} | {other['missing']} |"
            )

        lines += [
            f"| majority class ({references['majority_class']['label']}) | "
            f"{_accuracy_cell(references['majority_class'])} | | | | |",
            f"| always neutral | {_accuracy_cell(references['always_neutral'])} | | | | |",
            "",
            "Discordant items per pair (first correct only / second correct only; exact McNemar p, descriptive):",
            "",
        ]

        for pair, counts in section["pairs"].items():
            lines.append(
                f"- {pair}: {counts['only_first_correct']} / {counts['only_second_correct']}; "
                f"p = {counts['mcnemar_exact_p_descriptive']:.3f}"
            )

        lines.append("")

        for title, key in (("stratum", "by_stratum"), ("anchor kind", "by_anchor_kind"), ("author", "by_author")):

            groups = sorted({name for measures in section["arms"].values() for name in measures[key]})
            lines += [f"Accuracy by {title}:", "", "| " + title + " | " + " | ".join(section["arms"]) + " |",
                      "|---|" + "---|" * len(section["arms"])]

            for name in groups:
                cells = [_accuracy_cell(measures[key][name]) for measures in section["arms"].values()]
                lines.append(f"| {name} | " + " | ".join(cells) + " |")

            lines.append("")

    return "\n".join(lines) + "\n"
