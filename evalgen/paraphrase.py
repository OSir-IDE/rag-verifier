"""
Paraphrased stratum (PREREGISTRATION_EVAL.md §4.2, §8).

A paraphraser rewrites an in-scope claim; check_paraphrase keeps the
rewrite only if the text changed and the detector reads back the same
sequence of quantities (kind and normalized value, in order of
appearance). The paraphraser must be a
different model from Qwen: the default backend is
Mistral-7B-Instruct-v0.3, with a revision that has no default and
must be fixed at the freeze.

torch / transformers are imported only when MistralParaphraser loads
the model, so importing this module stays lightweight.
"""

from .detector import detect, sentence_candidate


MISTRAL_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"

# DRAFT: to be frozen together with the revision (§7.1).
PARAPHRASE_PROMPT = (
    "Rewrite the following sentence with different wording but exactly the same meaning. "
    "Keep every number, unit and value exactly as written. "
    "Answer with the rewritten sentence only.\n\n"
    "Sentence: {sentence}"
)


# ============================================================
# CHECK
# ============================================================

def check_paraphrase(original, paraphrased):

    """
    Returns None if the paraphrase is acceptable, otherwise the
    exclusion reason.

    The whole sequence of detected quantities (kind, normalized value,
    in order of appearance) must be identical: reordering two counts
    can change which one the pipeline takes as the anchor. When the
    sequence differs, the more specific anchor_missing / anchor_changed
    are reported if the claim's anchor itself is affected, otherwise
    quantity_sequence_changed.
    """

    if not paraphrased or not paraphrased.strip():
        return "empty"

    if paraphrased.strip() == original.strip():
        return "unchanged"

    def sequence(text):
        return [(quantity.kind, quantity.value) for quantity in detect(text)]

    if sequence(paraphrased) == sequence(original):
        return None

    before = sentence_candidate(original).quantity
    after = sentence_candidate(paraphrased).quantity

    if before is not None and after is None:
        return "anchor_missing"

    if before is not None and (after.kind, after.value) != (before.kind, before.value):
        return "anchor_changed"

    return "quantity_sequence_changed"


# ============================================================
# MISTRAL BACKEND
# ============================================================

class MistralParaphraser:

    """
    Greedy, 4-bit Mistral-7B-Instruct paraphraser (CUDA only).
    """

    def __init__(
        self,
        revision,
        model_name=MISTRAL_MODEL,
        device=0,
        max_new_tokens=96,
        prompt=PARAPHRASE_PROMPT,
    ):

        if not revision:
            raise ValueError(
                "MistralParaphraser needs an explicit revision (commit hash), "
                "fixed at the freeze."
            )

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("MistralParaphraser requires CUDA.")

        self.torch = torch
        self.model_name = model_name
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.prompt = prompt

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": device},
        )
        self.model.eval()

    def describe(self):

        return {"model": self.model_name, "revision": self.revision, "prompt": self.prompt}

    @staticmethod
    def clean_output(text):

        """
        First non-empty line, without surrounding quotes or a
        "Sentence:" style prefix.
        """

        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]

        if not lines:
            return ""

        line = lines[0]

        for prefix in ("Rewritten sentence:", "Sentence:", "Paraphrase:"):
            if line.lower().startswith(prefix.lower()):
                line = line[len(prefix):].strip()

        return line.strip("\"'“”‘’ ")

    def paraphrase(self, sentence):

        messages = [{"role": "user", "content": self.prompt.format(sentence=sentence)}]

        # return_dict=True: always a mapping (input_ids, attention_mask),
        # which is what transformers 5 returns anyway.
        batch = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        )
        encoded = {key: value.to(self.model.device) for key, value in batch.items()}
        input_length = encoded["input_ids"].shape[1]

        with self.torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the tokens generated after the prompt.
        return self.clean_output(
            self.tokenizer.decode(output[0, input_length:], skip_special_tokens=True)
        )

    def close(self):

        self.model = None
        self.tokenizer = None
        self.torch.cuda.empty_cache()

    def __enter__(self):

        return self

    def __exit__(self, *exc):

        self.close()
