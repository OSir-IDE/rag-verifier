import gc
import json

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

from .relation import (
    RelationVerifier,
    RelationDecision,
)

from .parsing import (
    comparable_values,
)

from .config import (
    QWEN_MODEL,
    QWEN_REVISION,
    resolve_revision,
)


# ============================================================
# FROZEN PROMPTS
# ============================================================

SLOT_SYSTEM_PROMPT = """
You are an evidential slot-sufficiency classifier.

You are NOT checking whether a target claim is true.

You receive:

1. a TARGET RELATION containing the placeholder <ANCHOR>
2. an EVIDENCE sentence

<ANCHOR> represents the factual VALUE or STATUS being verified.

Your task:

Decide whether the EVIDENCE explicitly states or directly assigns
a value/status to the SAME factual attribute represented by <ANCHOR>.

Important distinction:

TOPIC RELEVANCE IS NOT ENOUGH.

Examples of NO SLOT:

- Target asks for a benchmark score.
  Evidence only says how many questions the benchmark contains.

- Target asks whether a kernel was usable.
  Evidence only says the kernel/configuration exists.

- Evidence says the document discusses a quantity but does not report it.

- Evidence says the status/result is unknown or not reported.

Examples of SLOT PRESENT:

- Target asks for a benchmark score.
  Evidence explicitly reports a score or number correct.

- Target asks for a memory cost.
  Evidence explicitly reports that memory cost.

- Target asks whether a kernel was usable.
  Evidence explicitly says it worked, failed, was usable, or was unavailable.

A value that CONTRADICTS the target is still SLOT PRESENT.
Do not compare it with the target answer.

If slot_present is true:
- slot_span must be an exact contiguous quotation from EVIDENCE
  that expresses the relevant factual attribute/value/status.

If slot_present is false:
- slot_span must be "".

Return JSON only:

{
  "slot_present": true,
  "slot_span": "exact evidence substring"
}

or

{
  "slot_present": false,
  "slot_span": ""
}

No explanation.
No markdown.
""".strip()


DECOMP_SYSTEM_PROMPT = """
You are a factual-relation identity classifier.

You are NOT deciding whether a factual VALUE is correct.

You receive:

1. a TARGET RELATION containing the placeholder <ANCHOR>
2. an EVIDENCE sentence

The factual value or status itself must be IGNORED.

Your task is to determine whether TARGET and EVIDENCE refer to the
same underlying factual relation.

Represent each side as:

SUBJECT / ENTITY:
    the object, system, event, benchmark, component, quantity,
    or phenomenon whose property is being described.

ATTRIBUTE / RELATION:
    the property, measurement, event position, score, status,
    or relation whose value would fill <ANCHOR>.

You must decide:

same_subject
same_attribute
relation_match

relation_match must be TRUE only when BOTH same_subject and
same_attribute are true.

IMPORTANT:

- Same topic is NOT enough.
- Same numeric type is NOT enough.
- Same value is NOT enough.
- Same unit is NOT enough.
- Same technical domain is NOT enough.

Allow genuine paraphrases.

Return JSON only:

{
  "target_subject": "...",
  "target_attribute": "...",
  "evidence_subject": "...",
  "evidence_attribute": "...",
  "same_subject": true,
  "same_attribute": true,
  "relation_match": true
}

No markdown.
No explanation outside JSON.
""".strip()


SOFT_SYSTEM_PROMPT = """
You are a semantic factual-relation compatibility classifier.

You are NOT checking whether a factual VALUE is correct.

The factual value/status must be ignored.

You receive:

1. a TARGET relation containing <ANCHOR>
2. an EVIDENCE sentence
3. a previous structural decomposition:

   TARGET SUBJECT
   TARGET ATTRIBUTE

   EVIDENCE SUBJECT
   EVIDENCE ATTRIBUTE

Your job is to judge SEMANTIC COMPATIBILITY, not literal string identity.


SUBJECT COMPATIBILITY

Choose exactly one:

"same"
"compatible"
"different"
"uncertain"


ATTRIBUTE COMPATIBILITY

Choose exactly one:

"same"
"paraphrase"
"insufficient"
"different"


A relation is accepted only if:

SUBJECT:
    same OR compatible

AND

ATTRIBUTE:
    same OR paraphrase


Be conservative about "compatible":

- same topic is not enough
- same unit is not enough
- same numerical type is not enough
- same hardware family is not enough
- same benchmark domain is not enough

But do NOT require literal wording or identical specificity.

Return JSON only:

{
  "subject_compatibility": "same|compatible|different|uncertain",
  "attribute_compatibility": "same|paraphrase|insufficient|different",
  "subject_reason": "...",
  "attribute_reason": "..."
}

No markdown.
""".strip()


SUBJECT_LABELS = {
    "same",
    "compatible",
    "different",
    "uncertain",
}


ATTRIBUTE_LABELS = {
    "same",
    "paraphrase",
    "insufficient",
    "different",
}


# ============================================================
# QWEN RELATION VERIFIER
# ============================================================

class QwenRelationVerifier(
    RelationVerifier
):

    """
    Frozen relation-verification backend derived from the
    Exp12D / Exp13B development architecture.

    It does NOT compare target and evidence factual values.

    It only answers:

        "Does this evidence provide the same factual relation?"

    The final value/status comparison remains deterministic.

    The default model and its pinned revision come from
    config.py (the revision used by this version of the code).
    """


    DEFAULT_MODEL = QWEN_MODEL

    DEFAULT_REVISION = QWEN_REVISION


    def __init__(
        self,
        model_name=None,
        max_attempts=3,
        device=0,
        revision=None,
    ):

        if not torch.cuda.is_available():

            raise RuntimeError(
                "QwenRelationVerifier currently "
                "requires CUDA."
            )


        self.model_name = (
            model_name
            or
            self.DEFAULT_MODEL
        )


        self.revision = resolve_revision(
            self.model_name,
            revision,
            self.DEFAULT_MODEL,
            self.DEFAULT_REVISION,
        )


        self.max_attempts = (
            max_attempts
        )


        self.device_index = (
            device
        )


        self.tokenizer = None
        self.model = None


        self._load_model()


    # ========================================================
    # MODEL LOADING
    # ========================================================

    def _load_model(self):

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,

            bnb_4bit_quant_type=
                "nf4",

            bnb_4bit_compute_dtype=
                torch.bfloat16,

            bnb_4bit_use_double_quant=
                True,
        )


        self.tokenizer = (
            AutoTokenizer
            .from_pretrained(
                self.model_name,

                revision=
                    self.revision,
            )
        )


        try:

            self.model = (
                AutoModelForCausalLM
                .from_pretrained(
                    self.model_name,

                    revision=
                        self.revision,

                    quantization_config=
                        bnb,

                    device_map={
                        "":
                            self.device_index
                    },

                    dtype=
                        torch.bfloat16,
                )
            )


        except TypeError:

            self.model = (
                AutoModelForCausalLM
                .from_pretrained(
                    self.model_name,

                    revision=
                        self.revision,

                    quantization_config=
                        bnb,

                    device_map={
                        "":
                            self.device_index
                    },

                    torch_dtype=
                        torch.bfloat16,
                )
            )


        self.model.eval()


    # ========================================================
    # GENERATION
    # ========================================================

    def _generate(
        self,
        system_prompt,
        user_prompt,
        max_new_tokens,
    ):

        messages = [
            {
                "role":
                    "system",

                "content":
                    system_prompt,
            },

            {
                "role":
                    "user",

                "content":
                    user_prompt,
            },
        ]


        rendered = (
            self.tokenizer
            .apply_chat_template(
                messages,

                tokenize=False,

                add_generation_prompt=True,
            )
        )


        encoded = self.tokenizer(
            rendered,

            return_tensors="pt",
        )


        device = next(
            self.model.parameters()
        ).device


        encoded = {
            key:
                value.to(
                    device
                )

            for key, value
            in encoded.items()
        }


        input_length = (
            encoded[
                "input_ids"
            ].shape[1]
        )


        with torch.inference_mode():

            output = (
                self.model.generate(
                    **encoded,

                    max_new_tokens=
                        max_new_tokens,

                    do_sample=False,

                    use_cache=True,

                    pad_token_id=
                        self.tokenizer
                        .eos_token_id,
                )
            )


        return (
            self.tokenizer.decode(
                output[
                    0,
                    input_length:
                ],

                skip_special_tokens=True,
            )
            .strip()
        )


    # ========================================================
    # JSON PARSING
    # ========================================================

    @staticmethod
    def _parse_json_object(
        text,
    ):

        cleaned = (
            text.strip()
            .replace(
                "```json",
                "",
            )
            .replace(
                "```",
                "",
            )
            .strip()
        )


        try:

            return json.loads(
                cleaned
            )

        except Exception:

            pass


        start = cleaned.find(
            "{"
        )

        end = cleaned.rfind(
            "}"
        )


        if (
            start >= 0
            and
            end > start
        ):

            try:

                return json.loads(
                    cleaned[
                        start:
                        end + 1
                    ]
                )

            except Exception:

                pass


        return None


    # ========================================================
    # B — SLOT SUFFICIENCY
    # ========================================================

    @staticmethod
    def _validate_slot(
        parsed,
        evidence,
    ):

        if not isinstance(
            parsed,
            dict,
        ):

            return None


        slot_present = (
            parsed.get(
                "slot_present"
            )
        )


        span = parsed.get(
            "slot_span",
            "",
        )


        if not isinstance(
            slot_present,
            bool,
        ):

            return None


        if not isinstance(
            span,
            str,
        ):

            return None


        span = span.strip()


        if not slot_present:

            return {
                "slot_present":
                    False,

                "slot_span":
                    "",
            }


        if len(
            span
        ) < 2:

            return None


        if (
            span not in evidence
            and
            span.lower()
            not in evidence.lower()
        ):

            return None


        return {
            "slot_present":
                True,

            "slot_span":
                span,
        }


    def _semantic_slot(
        self,
        masked_claim,
        evidence,
        anchor_kind,
    ):

        repair = None


        for attempt in range(
            1,
            self.max_attempts + 1,
        ):

            repair_text = ""


            if repair:

                repair_text = (
                    "\n\nPREVIOUS OUTPUT INVALID:\n"
                    f"{repair}\n"
                    "Return corrected JSON only."
                )


            prompt = f"""
TARGET RELATION:
{masked_claim}

ANCHOR TYPE:
{anchor_kind}

EVIDENCE:
{evidence}

Does the evidence explicitly provide the same factual slot
represented by <ANCHOR>?

Remember:
- topic relevance alone is insufficient
- contradictory values still count as slot present
- unknown/not reported means no slot

{repair_text}

Return JSON only.
""".strip()


            raw = self._generate(
                SLOT_SYSTEM_PROMPT,
                prompt,
                120,
            )


            parsed = (
                self._parse_json_object(
                    raw
                )
            )


            valid = (
                self._validate_slot(
                    parsed,
                    evidence,
                )
            )


            if valid is not None:

                return {
                    **valid,

                    "valid":
                        True,

                    "attempts":
                        attempt,

                    "raw":
                        raw,
                }


            repair = (
                "Invalid JSON or slot_span."
            )


        return {
            "slot_present":
                False,

            "slot_span":
                "",

            "valid":
                False,

            "attempts":
                self.max_attempts,

            "raw":
                None,
        }


    # ========================================================
    # RIGID DECOMPOSITION
    # ========================================================

    @staticmethod
    def _validate_decomposition(
        parsed,
    ):

        if not isinstance(
            parsed,
            dict,
        ):

            return None


        text_fields = [
            "target_subject",
            "target_attribute",
            "evidence_subject",
            "evidence_attribute",
        ]


        bool_fields = [
            "same_subject",
            "same_attribute",
            "relation_match",
        ]


        for field in text_fields:

            if not isinstance(
                parsed.get(
                    field
                ),
                str,
            ):

                return None


        for field in bool_fields:

            if not isinstance(
                parsed.get(
                    field
                ),
                bool,
            ):

                return None


        expected = (
            parsed[
                "same_subject"
            ]
            and
            parsed[
                "same_attribute"
            ]
        )


        if (
            parsed[
                "relation_match"
            ]
            !=
            expected
        ):

            return None


        return parsed


    def _decompose(
        self,
        masked_claim,
        evidence,
        anchor_kind,
    ):

        repair = None


        for attempt in range(
            1,
            self.max_attempts + 1,
        ):

            repair_text = ""


            if repair:

                repair_text = (
                    "\n\nPREVIOUS OUTPUT INVALID:\n"
                    f"{repair}\n"
                    "Return corrected JSON only."
                )


            prompt = f"""
TARGET RELATION:
{masked_claim}

ANCHOR TYPE:
{anchor_kind}

EVIDENCE:
{evidence}

Decompose TARGET and EVIDENCE into:

- subject/entity
- attribute/relation

Then decide whether they describe the SAME factual relation.

IGNORE the actual factual value/status.

{repair_text}

Return JSON only.
""".strip()


            raw = self._generate(
                DECOMP_SYSTEM_PROMPT,
                prompt,
                220,
            )


            parsed = (
                self._parse_json_object(
                    raw
                )
            )


            valid = (
                self._validate_decomposition(
                    parsed
                )
            )


            if valid is not None:

                return {
                    **valid,

                    "valid":
                        True,

                    "attempts":
                        attempt,

                    "raw":
                        raw,
                }


            repair = (
                "Invalid decomposition JSON."
            )


        return {
            "target_subject":
                "",

            "target_attribute":
                "",

            "evidence_subject":
                "",

            "evidence_attribute":
                "",

            "same_subject":
                False,

            "same_attribute":
                False,

            "relation_match":
                False,

            "valid":
                False,

            "attempts":
                self.max_attempts,

            "raw":
                None,
        }


    # ========================================================
    # SOFT COMPATIBILITY
    # ========================================================

    @staticmethod
    def _validate_soft(
        parsed,
    ):

        if not isinstance(
            parsed,
            dict,
        ):

            return None


        subject = (
            str(
                parsed.get(
                    "subject_compatibility",
                    "",
                )
            )
            .strip()
            .lower()
        )


        attribute = (
            str(
                parsed.get(
                    "attribute_compatibility",
                    "",
                )
            )
            .strip()
            .lower()
        )


        if subject not in SUBJECT_LABELS:

            return None


        if attribute not in ATTRIBUTE_LABELS:

            return None


        return {
            "subject_compatibility":
                subject,

            "attribute_compatibility":
                attribute,

            "subject_reason":
                str(
                    parsed.get(
                        "subject_reason",
                        "",
                    )
                ).strip(),

            "attribute_reason":
                str(
                    parsed.get(
                        "attribute_reason",
                        "",
                    )
                ).strip(),
        }


    def _soft_relation(
        self,
        masked_claim,
        evidence,
        anchor_kind,
        decomposition,
    ):

        repair = None


        for attempt in range(
            1,
            self.max_attempts + 1,
        ):

            repair_text = ""


            if repair:

                repair_text = (
                    "\n\nPREVIOUS OUTPUT INVALID:\n"
                    f"{repair}\n"
                    "Return corrected JSON only."
                )


            prompt = f"""
TARGET RELATION:
{masked_claim}

EVIDENCE:
{evidence}

ANCHOR TYPE:
{anchor_kind}


PREVIOUS STRUCTURAL DECOMPOSITION

TARGET SUBJECT:
{decomposition['target_subject']}

TARGET ATTRIBUTE:
{decomposition['target_attribute']}

EVIDENCE SUBJECT:
{decomposition['evidence_subject']}

EVIDENCE ATTRIBUTE:
{decomposition['evidence_attribute']}


Classify semantic compatibility.

Ignore the factual value/status itself.

{repair_text}

Return JSON only.
""".strip()


            raw = self._generate(
                SOFT_SYSTEM_PROMPT,
                prompt,
                220,
            )


            parsed = (
                self._parse_json_object(
                    raw
                )
            )


            valid = (
                self._validate_soft(
                    parsed
                )
            )


            if valid is not None:

                subject_ok = (
                    valid[
                        "subject_compatibility"
                    ]
                    in
                    {
                        "same",
                        "compatible",
                    }
                )


                attribute_ok = (
                    valid[
                        "attribute_compatibility"
                    ]
                    in
                    {
                        "same",
                        "paraphrase",
                    }
                )


                return {
                    **valid,

                    "relation_match":
                        (
                            subject_ok
                            and
                            attribute_ok
                        ),

                    "valid":
                        True,

                    "attempts":
                        attempt,

                    "raw":
                        raw,
                }


            repair = (
                "Invalid soft relation JSON."
            )


        return {
            "subject_compatibility":
                "uncertain",

            "attribute_compatibility":
                "insufficient",

            "subject_reason":
                "",

            "attribute_reason":
                "",

            "relation_match":
                False,

            "valid":
                False,

            "attempts":
                self.max_attempts,

            "raw":
                None,
        }


    # ========================================================
    # PUBLIC VERIFY
    # ========================================================

    def verify(
        self,
        masked_claim,
        evidence,
        anchor_kind,
    ):

        # ----------------------------------------------------
        # B
        # ----------------------------------------------------

        semantic = (
            self._semantic_slot(
                masked_claim=
                    masked_claim,

                evidence=
                    evidence,

                anchor_kind=
                    anchor_kind,
            )
        )


        # ----------------------------------------------------
        # Candidate-value fast path
        # ----------------------------------------------------

        evidence_values = (
            comparable_values(
                evidence,
                {
                    "kind":
                        anchor_kind
                },
            )
        )


        deterministic_candidate = (
            len(
                evidence_values
            )
            >
            0
        )


        current_slot = (
            deterministic_candidate
            or
            semantic[
                "slot_present"
            ]
        )


        # No factual candidate at all.
        if not current_slot:

            return RelationDecision(
                relation_match=False,

                label=
                    "insufficient",

                confidence=None,

                metadata={
                    "semantic_slot":
                        semantic,

                    "candidate_values":
                        evidence_values,

                    "deterministic_candidate":
                        deterministic_candidate,

                    "current_slot":
                        False,

                    "D_soft_slot":
                        False,

                    "rescue_condition":
                        False,

                    "E_consistency_slot":
                        False,
                },
            )


        # ----------------------------------------------------
        # Rigid decomposition
        # ----------------------------------------------------

        decomposition = (
            self._decompose(
                masked_claim=
                    masked_claim,

                evidence=
                    evidence,

                anchor_kind=
                    anchor_kind,
            )
        )


        # ----------------------------------------------------
        # Soft compatibility
        # ----------------------------------------------------

        soft = (
            self._soft_relation(
                masked_claim=
                    masked_claim,

                evidence=
                    evidence,

                anchor_kind=
                    anchor_kind,

                decomposition=
                    decomposition,
            )
        )


        # ----------------------------------------------------
        # D
        # ----------------------------------------------------

        D_soft_slot = (
            current_slot
            and
            soft[
                "relation_match"
            ]
        )


        # ----------------------------------------------------
        # E — consistency rescue
        # ----------------------------------------------------

        rescue_condition = (
            current_slot
            and
            semantic[
                "slot_present"
            ]
            and
            decomposition[
                "same_subject"
            ]
        )


        E_consistency_slot = (
            D_soft_slot
            or
            rescue_condition
        )


        # ----------------------------------------------------
        # Diagnostic label only.
        #
        # This does NOT influence relation_match.
        # ----------------------------------------------------

        if E_consistency_slot:

            label = (
                "same_relation"
            )


        elif (
            soft[
                "subject_compatibility"
            ]
            ==
            "different"
            or
            soft[
                "attribute_compatibility"
            ]
            ==
            "different"
        ):

            label = (
                "different_relation"
            )


        else:

            label = (
                "insufficient"
            )


        return RelationDecision(
            relation_match=
                E_consistency_slot,

            label=
                label,

            confidence=None,

            metadata={
                "semantic_slot":
                    semantic,

                "candidate_values":
                    evidence_values,

                "deterministic_candidate":
                    deterministic_candidate,

                "current_slot":
                    current_slot,

                "decomposition":
                    decomposition,

                "soft_relation":
                    soft,

                "D_soft_slot":
                    D_soft_slot,

                "rescue_condition":
                    rescue_condition,

                "E_consistency_slot":
                    E_consistency_slot,
            },
        )


    # ========================================================
    # MEMORY MANAGEMENT
    # ========================================================

    def close(self):

        if self.model is not None:

            del self.model

            self.model = None


        if self.tokenizer is not None:

            del self.tokenizer

            self.tokenizer = None


        gc.collect()


        if torch.cuda.is_available():

            torch.cuda.empty_cache()


    def __enter__(self):

        return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()
