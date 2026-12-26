# rag_verifier

[![tests](https://github.com/OSir-IDE/rag-verifier/actions/workflows/tests.yml/badge.svg)](https://github.com/OSir-IDE/rag-verifier/actions/workflows/tests.yml)

Checks whether a claim is supported or contradicted by retrieved evidence, and
labels the relation as `entailment`, `contradiction`, `neutral` or `conflict`.

LLMs are good at telling whether two sentences talk about the same thing, and
unreliable at comparing the exact values inside them (`72 KiB` vs `56 KiB`,
`7/10` vs `8/10`). rag_verifier splits the job accordingly: **the LLM only
decides whether the evidence is about the same subject and attribute; the values
are compared by deterministic code.** A wrong number therefore cannot be
"talked into" a match.

```mermaid
flowchart LR
    C[Claim + evidence] --> R[Rank evidence<br/>CrossEncoder, top-k]
    R --> A[Extract anchor<br/>score, range, size,<br/>tokens, polarity]
    A --> Q[Same subject?<br/>Qwen2.5-7B,<br/>value masked]
    Q --> S[Compare values<br/>deterministic code]
    S --> G[Aggregate top-k<br/>entailment / contradiction /<br/>neutral / conflict]
```

Independent project, started from the topics of the LUISS course "AI Frontiers:
Large Language Models" and developed on my own. Version 0.2.1.

**Highlights:** pure-Python core with no dependencies, pluggable relation
backend, model revisions pinned for reproducibility, 465 tests that run without
a GPU, a written code audit (`AUDIT.md`), and a preregistered evaluation
(`PREREGISTRATION_EVAL.md`).

## Evaluation

Version 0.2.1 was run once, on 2026-12-26, on a new held-out set built from
public Hugging Face model cards. The plan, its dated amendments and the full
results are in `PREREGISTRATION_EVAL.md` (in Italian). **The analysis is
descriptive only: it does not show that one arm is better than another.**

Correct answers with four labels, and Wilson 95% intervals:

| Arm | In scope (n = 52) | Out of scope (n = 50) |
|---|---|---|
| Full pipeline | 43, 82.7% [70.3, 90.6] | 18, 36.0% [24.1, 49.9] |
| Qwen2.5-7B asked directly | 36, 69.2% [55.7, 80.1] | 35, 70.0% [56.2, 80.9] |
| Pipeline without the Qwen gate | 37, 71.2% [57.7, 81.7] | 18, 36.0% [24.1, 49.9] |
| Symbolic comparison only | 35, 67.3% [53.8, 78.5] | 18, 36.0% [24.1, 49.9] |
| Always `neutral` | 18, 34.6% [23.2, 48.2] | 16, 32.0% [20.8, 45.8] |

"In scope" means claims with a numeric anchor the code supports; "out of scope"
means other quantities (dates, durations, percentages, MB/GB).

What these cases show:

- **Conflicting evidence** is where the pipeline and Qwen alone differ most:
  10/10 against 4/10. On plain contradictions both get 11/12, and on
  entailments both get 12/12.
- **Wrong subject is the main weakness.** When the evidence states the value for
  a different subject, the pipeline answers correctly in 1 case out of 9 (Qwen
  alone: 0/9). These are 8 of its 9 in-scope errors, and all 8 are false
  `entailment` verdicts.
- **Out of scope** the pipeline does little better than always answering
  `neutral`; Qwen alone does better.

Read the numbers with these limits:

- 49 of the 52 in-scope claims are token counts, all from English model cards;
  the other anchor kinds are too few to say anything, or absent.
- Labels come from how the cases were built. They were checked by an LLM (1
  disagreement and 6 malformed sentences out of 106, all kept), not by a human.
- A first held-out set failed the quality check and was discarded before any arm
  was run; the generator was then fixed and documents were added. This and the
  other deviations from the original plan are declared in the amendments.
- The conflicting evidence is synthetic, and claims from the same document or
  author are not independent.

Earlier experimental results concern v0.1 (commit `e046cd1`) and are not
reproduced with this code. `AUDIT.md`, `PREREGISTRATION_EVAL.md` and the commit
messages are in Italian.

## How it works

For each claim, the pipeline (`RAGVerifier`):

1. **Ranks** the evidence sentences with a CrossEncoder and keeps the top-k
   (default 3). The score only orders the evidence: there is no relevance
   threshold. Without a ranker, the input order is kept.
2. **Extracts an anchor** from the claim: the specific value or status being
   claimed. Five kinds are recognised: scores (`7/10`, `7 out of 10`), k-ranges
   (`2k to 5k`), sizes in KiB, token counts (`8,192 tokens`, `128K tokens`,
   `3.9T tokens`) and polarity
   (a fixed list of phrases such as `was usable` / `not usable`). A claim
   without an anchor is `neutral` and no model is called.
3. **Checks the relation** for each evidence sentence: the claim with the anchor
   masked (`<ANCHOR>`) and the evidence go to a relation verifier, which only
   decides whether the evidence talks about the same subject and attribute.
   The default backend, `QwenRelationVerifier`, asks Qwen2.5-7B-Instruct
   (4-bit, CUDA) three structured questions. It never compares values.
4. **Compares values** deterministically (`symbolic.py`): if the relation holds
   and the evidence states a value of the same kind, the claim is entailed when
   the value matches and contradicted when it does not. Several distinct
   values with the target among them give `neutral` (ambiguous).
5. **Aggregates** the top-k: support only → `entailment`; contradiction only →
   `contradiction`; both → `conflict`; neither → `neutral`. `conflict` comes
   only from this step.

## Limitations

- **Anchors only.** Only claims with one of the five anchor kinds are verified;
  everything else is `neutral`. If a claim has several anchors, only one is
  checked. Values written in other formats (e.g. `72KB`, `seventy-two KiB`)
  are not recognised.
- **Anchor priority.** Scores are looked for before token counts: in a claim
  about tokens that also contains an `X/Y` pair, the score is taken as the
  anchor.
- **Score forms.** Only `X/Y` and `X out of Y` are scores; forms such as
  `X of Y` are not recognised.
- **Decimal token suffixes.** `K`, `M`, `B`, `T` are powers of ten: `128K tokens`
  is 128,000, so a claim of `128K tokens` against evidence of `131,072 tokens`
  is a contradiction.
- **Subject mismatches are mostly missed.** In the evaluation, evidence about a
  different subject was recognised as unrelated in 1 in-scope case out of 9.
- **English only.** Polarity phrases, number words (`one` to `ten`), `out of`
  and the prompts are English. Symbolic anchors such as `7/10` or `72 KiB` are
  matched in any language, but non-English claims are untested.
- **Role inversion is not detected.** Nothing in the code checks argument roles
  ("A beat B" vs "B beat A"); catching it depends entirely on the relation
  verifier's judgement of the subject, and no test covers it.
- **Synthetic data.** The claims and evidence used during development were
  synthetic and designed by the same person who wrote the rules, so the rules
  (phrase lists, anchor kinds, prompt examples) may fit that data better than
  real text.
- **Hand-written rules.** Polarity is a closed list of phrases; negation is
  recognised only right before a listed phrase (`not`, `never`, `n't`).
- **Hardware.** `QwenRelationVerifier` requires CUDA (4-bit quantisation via
  bitsandbytes); the GPU tests refuse to start with less than 5.6 GiB of free
  VRAM.

## Installation

```bash
pip install -e .
```

installs the symbolic core and the pipeline with no third-party dependencies.
For the model backends and the tests:

```bash
pip install -e ".[models,dev]"
```

On a CUDA machine install the matching PyTorch wheel first (see pytorch.org).
The versions this code was tested with are in `requirements_snapshot.txt`.

## Usage

Without models, with your own relation verifier:

```python
from rag_verifier import RAGVerifier
from rag_verifier.relation import RelationDecision, RelationVerifier


class SameRelation(RelationVerifier):

    def verify(self, masked_claim, evidence, anchor_kind):
        return RelationDecision(relation_match=True, label="same_relation")


verifier = RAGVerifier(relation_verifier=SameRelation())

result = verifier.verify(
    "The checkpoint-index overhead was exactly 72 KiB per shard.",
    ["Checkpoint-index metadata consumed 56 KiB per shard."],
)

print(result.verdict)  # contradiction
```

With the default backends (needs the `models` extra and CUDA):

```python
from rag_verifier import CrossEncoderRanker, QwenRelationVerifier, RAGVerifier

with QwenRelationVerifier() as relation:
    verifier = RAGVerifier(
        relation_verifier=relation,
        evidence_ranker=CrossEncoderRanker(device="cpu"),
        top_k=3,
    )
    result = verifier.verify(claim, evidence_sentences)
```

`result.metadata["evidence_results"]` holds the per-evidence decisions;
`rag_verifier.trace_verification_result` flattens them for inspection.

## Models and revisions

| Role | Model | Revision used by this version of the code |
|---|---|---|
| Ranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | `1427fd652930e4ba29e8149678df786c240d8825` |
| Relation verifier | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |

The defaults live in `rag_verifier/config.py`. Pass `revision=` (and
`model_name=`) to `CrossEncoderRanker` or `QwenRelationVerifier` to override
them; a different `model_name` without `revision` uses that repository's
default branch.

## Tests

```bash
python -m pytest -q
```

runs the tests that need no GPU (a scripted relation verifier replaces Qwen).
Tests that load the real models are marked `gpu` and skipped by default:

```bash
python -m pytest -q -m gpu
```

They load the CrossEncoder (CPU) and Qwen (CUDA) once per session. One case
(`score-contradiction`) is marked `xfail`: the relation gate discards the
contradicting evidence, a behaviour already present in v0.1.

## Changelog

- **0.2.1** (2026-10-21): token counts with a magnitude suffix are recognised
  as anchors and values, integers and decimals (`128K tokens`, `50B tokens`,
  `3.9T tokens`, `1M token`, `32k-token`), normalised with K = 10³, M = 10⁶,
  B = 10⁹, T = 10¹². Found on the development pilot, where 10 of 11 wrong
  `neutral` answers came from claims the parser could not read. Anchor priority
  and score forms are unchanged (see Limitations).
- **0.2.0**: tests, fixes of the bugs found by the audit (`AUDIT.md` §6.4),
  packaging, single version, pinned model revisions.
- **v0.1** (commit `e046cd1`): the snapshot the experimental results refer to.

## Repository layout

| Path | Content |
|---|---|
| `rag_verifier/pipeline.py` | `RAGVerifier`: ranking, per-evidence verification, aggregation |
| `rag_verifier/parsing.py` | anchor extraction, masking, value extraction |
| `rag_verifier/symbolic.py` | deterministic value comparison |
| `rag_verifier/relation.py` | `RelationVerifier` interface |
| `rag_verifier/qwen_relation.py` | Qwen relation backend |
| `rag_verifier/ranker.py` | CrossEncoder ranker |
| `rag_verifier/config.py` | default models and pinned revisions |
| `rag_verifier/diagnostics.py` | flat traces of per-evidence decisions |
| `tools/replay_symbolic.py` | replays recorded relation decisions through the v0.1, current and removed `symbolic_hardened` comparisons (old ones read from git) |
| `AUDIT.md` | code audit of v0.1 (in Italian) |
| `evalgen/`, `tools/generate_eval.py`, `tools/run_eval.py`, `tools/analyze_eval.py` | evaluation: builds the held-out set from public documents, runs the arms, analyses the results |
| `PREREGISTRATION_EVAL.md` | preregistered evaluation plan with dated amendments (in Italian) |

## License

MIT, see [LICENSE](LICENSE).
