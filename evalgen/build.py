"""
Build the evaluation set from a verified document folder
(PREREGISTRATION_EVAL.md §4.2, §7.3, §8).

Determinism: every random choice comes from a random.Random seeded
by SHA-256 of (seed, ...) — never Python's hash() or the global
random state — and every iteration runs over sorted inputs. The
same seed, documents and code give byte-identical outputs.

Outputs (in an output folder that must not already contain them):

    items.jsonl     one claim per line
    manifest.json   seed, generator commit, document hashes,
                    configuration, counts, exclusions, file hashes

No timestamps are written, so two runs can be compared byte by byte.
"""

import hashlib
import json
import random
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .detector import (
    IN_SCOPE_KINDS,
    POLARITY_KIND,
    Candidate,
    detect,
    sentence_candidate,
)
from .documents import load_documents
from .paraphrase import check_paraphrase
from .operators import (
    conflicting_copy,
    find_subject,
    perturb_polarity,
    perturb_value,
    swap_subject,
)
from .quality import claim_problem, fills_slot, mentions_value


ROOT = Path(__file__).resolve().parents[1]

ITEMS_NAME = "items.jsonl"
MANIFEST_NAME = "manifest.json"

STRATA = (
    "entailment",
    "contradiction",
    "neutral_subject",
    "neutral_slot",
    "conflict",
)

LABELS = {
    "entailment": "entailment",
    "contradiction": "contradiction",
    "neutral_subject": "neutral",
    "neutral_slot": "neutral",
    "conflict": "conflict",
}

# Shares of §4.3 (70 / 70 / 50 / 50 / 60 out of 300).
STRATUM_SHARES = {
    "entailment": 70,
    "contradiction": 70,
    "neutral_subject": 50,
    "neutral_slot": 50,
    "conflict": 60,
}

GROUPS = ("in_scope", "out_of_scope", "polarity")

POOL_SIZE = 5
MAX_PER_DOCUMENT = 15

_WORDS = re.compile(r"[a-z]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or "
    "that the this to was were with".split()
)


def default_quotas(n):

    """
    Split n over the strata with the §4.3 shares (largest
    remainder, ties broken by STRATA order).
    """

    total = sum(STRATUM_SHARES.values())
    exact = {s: n * STRATUM_SHARES[s] / total for s in STRATA}
    quotas = {s: int(exact[s]) for s in STRATA}

    by_remainder = sorted(STRATA, key=lambda s: (-(exact[s] - quotas[s]), STRATA.index(s)))

    for stratum in by_remainder[: n - sum(quotas.values())]:
        quotas[stratum] += 1

    return quotas


@dataclass(frozen=True)
class GenerationConfig:

    seed: int
    in_scope_quotas: dict
    out_of_scope_quotas: dict
    # Polarity has no quota: every polarity claim the documents
    # allow, within the per-document cap (§4.2).
    max_per_document: int = MAX_PER_DOCUMENT
    pool_size: int = POOL_SIZE
    # Paraphrased stratum (§4.2): in-scope claims rewritten by a
    # paraphraser; 0 skips the stratum.
    n_paraphrase: int = 0

    def quotas(self, group):

        return {
            "in_scope": self.in_scope_quotas,
            "out_of_scope": self.out_of_scope_quotas,
            "polarity": None,
        }[group]

    def to_dict(self):

        return {
            "seed": self.seed,
            "in_scope_quotas": dict(sorted(self.in_scope_quotas.items())),
            "out_of_scope_quotas": dict(sorted(self.out_of_scope_quotas.items())),
            "max_per_document": self.max_per_document,
            "pool_size": self.pool_size,
            "n_paraphrase": self.n_paraphrase,
        }


def derive_seed(*parts):

    digest = hashlib.sha256(":".join(str(part) for part in parts).encode("utf-8")).hexdigest()

    return int(digest[:16], 16)


# ============================================================
# PER-DOCUMENT VIEW
# ============================================================

@dataclass
class _DocumentView:

    doc_id: str
    sentences: list
    candidates: list = field(default_factory=list)
    kinds: list = field(default_factory=list)
    subjects: list = field(default_factory=list)

    @classmethod
    def build(cls, document):

        sentences = []
        seen = set()

        # Duplicated sentences would let a "distractor" restate the
        # source, so only the first occurrence is kept.
        for sentence in document.sentences:
            if sentence not in seen:
                seen.add(sentence)
                sentences.append(sentence)

        view = cls(document.doc_id, sentences)

        for sentence in sentences:
            candidate = sentence_candidate(sentence)
            problem = claim_problem(sentence) if candidate.group else None
            view.candidates.append(Candidate(None, None, problem) if problem else candidate)
            view.kinds.append({quantity.kind for quantity in detect(sentence)})
            span = find_subject(sentence)
            view.subjects.append(sentence[slice(*span)].lower() if span else None)

        return view


def _content_words(text):

    return {word for word in _WORDS.findall(text.lower()) if word not in _STOPWORDS}


# Units and number suffixes say nothing about the topic.
_UNIT_WORDS = frozenset("k m b t kib kb mb gb tb mib gib tib token tokens percent ms s".split())

SAME_TOPIC_WORDS = 2


def _same_topic(a, b):

    return len((_content_words(a) & _content_words(b)) - _UNIT_WORDS) >= SAME_TOPIC_WORDS


def _distractors(view, source, claim, stratum, banned_subjects, needed, rng):

    """
    Pick `needed` distractors from the same document.

    Never: the source sentence; markup, changelog lines and
    fragments (claim_problem); for neutral_slot, any sentence with a
    quantity of the same kind or that may still give the removed
    value; for contradiction, any sentence with the value of the
    claim; any sentence with a quantity of the same kind about a
    banned subject or, when a subject is unknown, on the same topic.

    neutral_slot prefers sentences on the same topic (word overlap);
    the other strata prefer same-kind sentences about another subject
    (hard negatives).
    """

    allowed = []
    quantity = view.candidates[source].quantity
    kind = quantity.kind
    claimed = sentence_candidate(claim).quantity

    for index, sentence in enumerate(view.sentences):

        same_kind = kind in view.kinds[index]

        if index == source or claim_problem(sentence) is not None:
            continue

        if stratum == "neutral_slot" and (same_kind or fills_slot(sentence, quantity)):
            continue

        if stratum == "contradiction" and mentions_value(sentence, claimed):
            continue

        if same_kind and view.subjects[index] in banned_subjects:
            continue

        if (
            same_kind
            and None in (view.subjects[source], view.subjects[index])
            and _same_topic(view.sentences[source], sentence)
        ):
            continue

        allowed.append(index)

    if len(allowed) < needed:
        return None

    if stratum == "neutral_slot":
        words = _content_words(view.sentences[source])
        rng.shuffle(allowed)
        allowed.sort(key=lambda index: -len(words & _content_words(view.sentences[index])))
        return allowed[:needed]

    hard = [index for index in allowed if kind in view.kinds[index]]
    soft = [index for index in allowed if kind not in view.kinds[index]]
    rng.shuffle(hard)
    rng.shuffle(soft)

    return (hard + soft)[:needed]


def _perturb(sentence, quantity, rng):

    if quantity.kind == POLARITY_KIND:
        return perturb_polarity(sentence, quantity, rng)

    return perturb_value(sentence, quantity, rng)


def _apply(operator, *args):

    """
    Run an operator. An exception never stops the generator: it
    means "operator not applicable" (§7.3), and its type is returned
    so it is counted apart (operator_errors) and stays visible.
    Returns (perturbation or None, error type name or None).
    """

    try:
        return operator(*args), None
    except Exception as error:
        return None, type(error).__name__


def _construct(view, source, stratum, group, config, rng):

    """
    One item for (source sentence, stratum). Returns
    (item, None, None) or (None, reason, operator error or None).
    """

    sentence = view.sentences[source]
    quantity = view.candidates[source].quantity
    subject = view.subjects[source]
    banned = {subject} if subject else set()

    fixed = [sentence]
    claim = sentence
    operator = "identity"

    if stratum == "contradiction":
        perturbation, error = _apply(_perturb, sentence, quantity, rng)
        if perturbation is None:
            return None, "operator_not_applicable", error
        claim, operator = perturbation.text, perturbation.operator

    elif stratum == "conflict":
        copy_operator = conflicting_copy if quantity.kind != POLARITY_KIND else perturb_polarity
        perturbation, error = _apply(copy_operator, sentence, quantity, rng)
        if perturbation is None:
            return None, "operator_not_applicable", error
        fixed = [sentence, perturbation.text]
        operator = perturbation.operator

    elif stratum == "neutral_subject":
        others = [s for index, s in enumerate(view.sentences) if index != source]
        perturbation, error = _apply(swap_subject, sentence, quantity, others, rng)
        if perturbation is None:
            return None, "operator_not_applicable", error
        claim, operator = perturbation.text, perturbation.operator
        banned = {perturbation.new_value.lower()}

    elif stratum == "neutral_slot":
        fixed = []

    if claim == sentence and stratum == "contradiction":
        return None, "value_unchanged", None

    needed = config.pool_size - len(fixed)
    chosen = _distractors(view, source, claim, stratum, banned, needed, rng)

    if chosen is None:
        return None, "pool_too_small", None

    pool = [(text, True) for text in fixed] + [(view.sentences[index], False) for index in chosen]
    rng.shuffle(pool)

    return {
        "doc_id": view.doc_id,
        "sentence_index": source,
        "gruppo": group,
        "strato": stratum,
        "tipo_ancora": quantity.kind,
        "operatore": operator,
        "etichetta": LABELS[stratum],
        "claim": claim,
        "pool": [text for text, _ in pool],
        "posizione_sorgente": [position for position, (_, is_source) in enumerate(pool) if is_source],
    }, None, None


def constructible_strata(documents, config, group, reasons=None, errors=None):

    """
    For the feasibility pilot: per document, one frozenset per
    candidate sentence of `group` with the strata that sentence can be
    built into. Each stratum is tried independently, with the same
    derived seeds as generate().

    If given, the Counters `reasons` and `errors` receive the reason
    of every failed (sentence, stratum) attempt and the operator
    error types.
    """

    result = {}

    for document in documents:

        view = _DocumentView.build(document)
        sentences = []

        for index, candidate in enumerate(view.candidates):

            if candidate.group != group:
                continue

            strata = set()

            for stratum in STRATA:
                rng = random.Random(derive_seed(config.seed, view.doc_id, index, stratum))
                item, reason, error = _construct(view, index, stratum, group, config, rng)
                if item is not None:
                    strata.add(stratum)
                    continue
                if reasons is not None:
                    reasons[reason] += 1
                if error and errors is not None:
                    errors[error] += 1

            sentences.append(frozenset(strata))

        result[document.doc_id] = sentences

    return result


# ============================================================
# GENERATION
# ============================================================

def generate(documents, config, paraphraser=None):

    """
    Returns (items, report). Filled in priority order under the
    per-document cap: in scope, out of scope, paraphrased (if
    config.n_paraphrase > 0, which requires a paraphraser), polarity.
    """

    if config.n_paraphrase and paraphraser is None:
        raise ValueError("n_paraphrase > 0 needs a paraphraser")

    views = [_DocumentView.build(document) for document in documents]
    per_document = Counter()
    exclusions = Counter()
    operator_errors = Counter()
    produced = {group: Counter() for group in GROUPS + ("paraphrased",)}
    items = []

    # Sentences with a usable quantity that cannot be a claim (§7.3).
    for view in views:
        exclusions.update(
            candidate.reason for candidate in view.candidates if candidate.reason.startswith("claim_")
        )

    def fill(group):

        quotas = config.quotas(group)
        remaining = dict(quotas) if quotas is not None else None

        slots = [
            (view, index)
            for view in views
            for index, candidate in enumerate(view.candidates)
            if candidate.group == group
        ]
        random.Random(derive_seed(config.seed, "allocation", group)).shuffle(slots)

        for view, index in slots:

            if remaining is not None and not any(remaining.values()):
                break

            if per_document[view.doc_id] >= config.max_per_document:
                exclusions["document_cap"] += 1
                continue

            if remaining is not None:
                # Least-filled stratum first, in proportion to its quota:
                # with too few sentences (amendment 3) the strata still
                # share them as the quotas do.
                order = sorted(
                    (s for s in STRATA if remaining[s] > 0),
                    key=lambda s: (-remaining[s] / quotas[s], STRATA.index(s)),
                )
            else:
                order = sorted(STRATA, key=lambda s: (produced[group][s], STRATA.index(s)))

            for stratum in order:

                rng = random.Random(derive_seed(config.seed, view.doc_id, index, stratum))
                item, reason, error = _construct(view, index, stratum, group, config, rng)

                if item is None:
                    exclusions[reason] += 1
                    if error:
                        operator_errors[error] += 1
                    continue

                item["_key"] = f"{view.doc_id}:{index}"
                items.append(item)
                per_document[view.doc_id] += 1
                produced[group][stratum] += 1
                if remaining is not None:
                    remaining[stratum] -= 1
                break

    def paraphrase():

        # In-scope claims in generation order, then shuffled with the
        # seed; each one is paraphrased at most once.
        sources = [item for item in items if item["gruppo"] == "in_scope"]
        random.Random(derive_seed(config.seed, "paraphrase")).shuffle(sources)
        made = 0

        for source in sources:

            if made >= config.n_paraphrase:
                break

            if per_document[source["doc_id"]] >= config.max_per_document:
                exclusions["document_cap"] += 1
                continue

            text = paraphraser.paraphrase(source["claim"])
            reason = check_paraphrase(source["claim"], text)

            if reason is not None:
                exclusions[f"paraphrase_{reason}"] += 1
                continue

            items.append({
                **source,
                "gruppo": "paraphrased",
                "claim": text,
                "operatore": source["operatore"] + "+paraphrase",
                "_key": source["_key"] + ":paraphrase",
                "_source_key": source["_key"],
            })
            per_document[source["doc_id"]] += 1
            produced["paraphrased"][source["strato"]] += 1
            made += 1

    fill("in_scope")
    fill("out_of_scope")

    if config.n_paraphrase:
        paraphrase()

    fill("polarity")

    random.Random(derive_seed(config.seed, "order")).shuffle(items)

    ids = {}

    for number, item in enumerate(items, start=1):
        item["id"] = f"{number:04d}"
        ids[item["_key"]] = item["id"]

    for item in items:
        source_key = item.pop("_source_key", None)
        item["parafrasi_di"] = ids[source_key] if source_key else None
        del item["_key"]

    shortfall = {
        group: {
            stratum: quota - produced[group][stratum]
            for stratum, quota in sorted(config.quotas(group).items())
            if produced[group][stratum] < quota
        }
        for group in ("in_scope", "out_of_scope")
    }

    if config.n_paraphrase:
        shortfall["paraphrased"] = max(0, config.n_paraphrase - sum(produced["paraphrased"].values()))

    report = {
        "produced": {
            group: dict(sorted(counts.items()))
            for group, counts in produced.items()
        },
        "produced_by_kind": dict(sorted(Counter(
            f"{item['gruppo']}/{item['tipo_ancora']}" for item in items
        ).items())),
        "shortfall": shortfall,
        "exclusions": dict(sorted(exclusions.items())),
        # Exceptions raised by operators; each one is also counted
        # in exclusions as operator_not_applicable.
        "operator_errors": dict(sorted(operator_errors.items())),
        "max_claims_in_one_document": max(per_document.values(), default=0),
    }

    return items, report


# ============================================================
# OUTPUT
# ============================================================

def _git_commit():

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            capture_output=True, encoding="utf-8", check=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
            capture_output=True, encoding="utf-8", check=True,
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None

    return commit, dirty


def _dump_json(data):

    return json.dumps(data, sort_keys=True, ensure_ascii=False)


def write_outputs(items, report, documents, config, out_dir, models=None):

    """
    Write items.jsonl and manifest.json. Refuses to overwrite.
    Returns the manifest.
    """

    out_dir = Path(out_dir)
    items_path = out_dir / ITEMS_NAME
    manifest_path = out_dir / MANIFEST_NAME

    for path in (items_path, manifest_path):
        if path.exists():
            raise FileExistsError(f"{path} already exists; use a new output folder")

    out_dir.mkdir(parents=True, exist_ok=True)

    items_bytes = "".join(_dump_json(item) + "\n" for item in items).encode("utf-8")
    items_path.write_bytes(items_bytes)

    commit, dirty = _git_commit()

    manifest = {
        "generator_commit": commit,
        "generator_dirty": dirty,
        "config": config.to_dict(),
        "documents": [
            {"doc_id": document.doc_id, "sha256": document.sha256}
            for document in documents
        ],
        "models": dict(sorted((models or {}).items())),
        "items": {
            "file": ITEMS_NAME,
            "count": len(items),
            "sha256": hashlib.sha256(items_bytes).hexdigest(),
        },
        **report,
    }

    manifest_path.write_bytes(
        (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )

    return manifest


def build(docs_folder, config, out_dir, paraphraser=None):

    """
    Load and verify documents, generate, write. Returns the manifest.
    """

    documents = load_documents(docs_folder)
    items, report = generate(documents, config, paraphraser)
    models = {"paraphraser": paraphraser.describe()} if config.n_paraphrase else None

    return write_outputs(items, report, documents, config, out_dir, models)
