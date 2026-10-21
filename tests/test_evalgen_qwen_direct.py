import subprocess
import sys

import pytest

from rag_verifier import config


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class Recorder:

    def __init__(self):

        self.loads = []
        self.chat = []
        self.generate_kwargs = None
        self.decoded = None


class FakeTokenizer:

    eos_token_id = 99

    def __init__(self, recorder):

        self.recorder = recorder

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):

        self.recorder.chat.append((messages, tokenize, add_generation_prompt))
        return "<rendered>" + messages[0]["content"]

    def __call__(self, text, return_tensors):

        return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    def decode(self, ids, skip_special_tokens):

        self.recorder.decoded = ids.tolist()
        return "  LABEL: neutral\n"


class FakeModel:

    def __init__(self, recorder):

        self.recorder = recorder

    def eval(self):

        return self

    def parameters(self):

        return iter([torch.zeros(1)])

    def generate(self, **kwargs):

        self.recorder.generate_kwargs = kwargs
        return torch.tensor([[1, 2, 3, 7, 8]])


@pytest.fixture
def recorder(monkeypatch):

    recorder = Recorder()

    class Tokenizers:
        @staticmethod
        def from_pretrained(name, **kwargs):
            recorder.loads.append(("tokenizer", name, kwargs.get("revision")))
            return FakeTokenizer(recorder)

    class Models:
        @staticmethod
        def from_pretrained(name, **kwargs):
            recorder.loads.append(("model", name, kwargs.get("revision")))
            return FakeModel(recorder)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(transformers, "AutoTokenizer", Tokenizers)
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", Models)
    monkeypatch.setattr(transformers, "BitsAndBytesConfig", lambda **kwargs: kwargs)

    return recorder


def test_import_does_not_load_torch():

    completed = subprocess.run(
        [sys.executable, "-c", "import sys, evalgen.qwen_direct; print('torch' in sys.modules)"],
        capture_output=True, text=True, check=True,
    )

    assert completed.stdout.strip() == "False"


def test_uses_the_pinned_qwen_revision(recorder):

    from evalgen.qwen_direct import QwenDirectGenerator

    generator = QwenDirectGenerator()

    assert recorder.loads == [
        ("tokenizer", config.QWEN_MODEL, config.QWEN_REVISION),
        ("model", config.QWEN_MODEL, config.QWEN_REVISION),
    ]
    assert generator.describe() == {
        "model": config.QWEN_MODEL,
        "revision": config.QWEN_REVISION,
        "max_new_tokens": 32,
        "decoding": "greedy",
    }


def test_generate_sends_one_user_message_and_decodes_greedily(recorder):

    from evalgen.qwen_direct import QwenDirectGenerator

    generator = QwenDirectGenerator()
    answer = generator.generate("PROMPT TEXT")

    assert recorder.chat == [([{"role": "user", "content": "PROMPT TEXT"}], False, True)]
    assert recorder.generate_kwargs["do_sample"] is False
    assert recorder.generate_kwargs["max_new_tokens"] == 32
    assert recorder.generate_kwargs["pad_token_id"] == 99
    # Only the new tokens are decoded, and the text is stripped.
    assert recorder.decoded == [7, 8]
    assert answer == "LABEL: neutral"


def test_cuda_is_required(monkeypatch):

    from evalgen.qwen_direct import QwenDirectGenerator

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA"):
        QwenDirectGenerator()


def test_close_releases_the_model(recorder):

    from evalgen.qwen_direct import QwenDirectGenerator

    with QwenDirectGenerator() as generator:
        pass

    assert generator.model is None and generator.tokenizer is None


def test_works_as_the_a2_backend_of_run(recorder, docs_folder, tmp_path):

    import json

    from evalgen.build import GenerationConfig, build, default_quotas
    from evalgen.qwen_direct import QwenDirectGenerator
    from evalgen.run import run

    build(docs_folder, GenerationConfig(1, default_quotas(10), default_quotas(5)), tmp_path / "set")

    class Ranker:
        def rank(self, claim, evidence_sentences):
            return [{"evidence": e, "score": 0.0, "rank": i} for i, e in enumerate(evidence_sentences, start=1)]

    run(
        tmp_path / "set" / "items.jsonl", tmp_path / "run", ["A2"],
        {"ranker": Ranker, "direct": QwenDirectGenerator},
        {"commit": "x"}, progress=lambda *a: None,
    )

    rows = [json.loads(l) for l in (tmp_path / "run" / "results" / "A2.jsonl").read_text(encoding="utf-8").splitlines()]

    assert rows and all(r["prediction"] == "neutral" and r["raw_output"] == "LABEL: neutral" for r in rows)
