# Task: label claims against evidence

Work only with the files in this folder. Do not open any other folder, do not search the web and do not write
code that decides the labels: read each case and judge it yourself.

## Part 1: `cases.jsonl`

Each line has `n`, `claim` and `evidence` (5 sentences taken from a model documentation page). Use only the evidence,
not what you know about the models. Choose one label:

- `entailment`: at least one sentence supports the claim, and none contradicts it.
- `contradiction`: at least one sentence is about the same subject and the same attribute but gives an incompatible
  value or status, and none supports the claim.
- `conflict`: at least one sentence supports the claim and at least one contradicts it.
- `neutral`: no sentence supports or contradicts the claim. A similar value about a different subject or a
  different attribute is neutral.

Every detail of the claim matters: subject, numbers, units, dates, names. Also set `well_formed` to `false` if the
claim is broken or meaningless as a sentence. A claim that is false, or odd but readable, is still well formed.

Write `answers_cases.jsonl`, one line per case, in the same order:
`{"n": 1, "label": "neutral", "well_formed": true, "reason": "one short sentence"}`

## Part 2: `paraphrases.jsonl`

Skip this part if the file is empty. Each line has `n`, `original` and `paraphrase`. Set `same_meaning` to `true` only
if the meaning is the same, including every quantity and which quantity refers to what.

Write `answers_paraphrases.jsonl`:
`{"n": 1, "same_meaning": true, "reason": "one short sentence"}`

## Before finishing

Check that every `n` has exactly one answer. Do not report totals or guess how the cases were built.
