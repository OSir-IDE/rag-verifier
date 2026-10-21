"""
Backend of arm A2, "Qwen direct" (PREREGISTRATION_EVAL.md §5,
amendment 4): Qwen2.5-7B-Instruct, same model and pinned revision as
the pipeline (rag_verifier/config.py), 4-bit NF4 like
QwenRelationVerifier, greedy decoding, one generation per prompt.

The prompt (evalgen/direct_prompt.py) is sent as the only user message,
with no system message. Qwen2.5's chat template then inserts its own
default system message; that is part of what the model receives.

torch / transformers are imported only when the model is loaded.
"""

from rag_verifier.config import QWEN_MODEL, QWEN_REVISION, resolve_revision


# Decision of 2026-10-21 (CLAUDE.md, "Stato del lavoro").
MAX_NEW_TOKENS = 32


class QwenDirectGenerator:

    """
    generate(prompt) -> raw text of the answer.
    """

    def __init__(self, model_name=None, revision=None, device=0, max_new_tokens=MAX_NEW_TOKENS):

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("QwenDirectGenerator requires CUDA.")

        self.torch = torch
        self.model_name = model_name or QWEN_MODEL
        self.revision = resolve_revision(self.model_name, revision, QWEN_MODEL, QWEN_REVISION)
        self.max_new_tokens = max_new_tokens

        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)

        options = dict(
            revision=self.revision,
            quantization_config=quantization,
            device_map={"": device},
        )

        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch.bfloat16, **options)
        except TypeError:
            # Older transformers only know torch_dtype.
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=torch.bfloat16, **options)

        self.model.eval()

    def describe(self):

        return {
            "model": self.model_name,
            "revision": self.revision,
            "max_new_tokens": self.max_new_tokens,
            "decoding": "greedy",
        }

    def generate(self, prompt):

        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        device = next(self.model.parameters()).device
        encoded = {key: value.to(device) for key, value in self.tokenizer(rendered, return_tensors="pt").items()}
        input_length = encoded["input_ids"].shape[1]

        with self.torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        return self.tokenizer.decode(output[0, input_length:], skip_special_tokens=True).strip()

    def close(self):

        self.model = None
        self.tokenizer = None

        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def __enter__(self):

        return self

    def __exit__(self, *exc):

        self.close()
