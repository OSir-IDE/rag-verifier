import json
import subprocess
import sys

import pytest

from evalgen.build import GenerationConfig, build, default_quotas
from evalgen.detector import sentence_candidate
from evalgen.paraphrase import (
    MISTRAL_MODEL,
    MistralParaphraser,
    check_paraphrase,
)

# docs_folder (synthetic development documents) is a fixture in conftest.py.


class PrefixParaphraser:

    """Keeps the value: 'X used 1 KiB.' -> 'According to the notes, x used 1 KiB.'"""

    def __init__(self):

        self.calls = 0

    def describe(self):

        return {"model": "fake-prefix", "revision": "none"}

    def paraphrase(self, sentence):

        self.calls += 1

        return "According to the notes, " + sentence[0].lower() + sentence[1:]


class EveryThirdBreaks(PrefixParaphraser):

    """Every third call changes the number, so the check must reject it."""

    def paraphrase(self, sentence):

        text = super().paraphrase(sentence)

        if self.calls % 3 == 0:
            return text.replace("1", "9", 1) if "1" in text else text.replace("2", "8", 1)

        return text


# ============================================================
# CHECK
# ============================================================

@pytest.mark.parametrize(
    "paraphrased, expected",
    [
        ("Per the notes, the cache used 72 KiB per shard.", None),
        ("Per the notes, the cache used 64 KiB per shard.", "anchor_changed"),
        ("Per the notes, the cache used 72 MB per shard.", "anchor_changed"),
        ("Per the notes, the cache used a lot of memory.", "anchor_missing"),
        ("The cache used 72 KiB per shard.", "unchanged"),
        ("   ", "empty"),
    ],
)
def test_check_paraphrase(paraphrased, expected):

    assert check_paraphrase("The cache used 72 KiB per shard.", paraphrased) == expected


@pytest.mark.parametrize(
    "original, paraphrased",
    [
        # Two token counts change order.
        (
            "The 64K tokens window was extended to 128K tokens.",
            "The 128K tokens window was extended from 64K tokens.",
        ),
        # Same anchor, another quantity moves.
        (
            "It reached 900 tokens/s with a context of 128K tokens.",
            "With a context of 128K tokens, it reached 900 tokens/s.",
        ),
        # The paraphrase adds a quantity.
        (
            "The context grew to 128K tokens.",
            "The context grew to 128K tokens in 2025-03-04.",
        ),
    ],
)
def test_changed_quantity_sequence_is_rejected(original, paraphrased):

    assert check_paraphrase(original, paraphrased) == "quantity_sequence_changed"


def test_same_quantity_sequence_is_accepted():

    assert check_paraphrase(
        "It reached 900 tokens/s with a context of 128K tokens.",
        "It hit 900 tokens/s using a context of 128K tokens.",
    ) is None


class AddsAQuantity(PrefixParaphraser):

    """Keeps the anchor but appends an extra quantity."""

    def paraphrase(self, sentence):

        return super().paraphrase(sentence).rstrip(".") + ", at 900 tokens/s."


def test_sequence_rejections_are_counted_apart(docs_folder, tmp_path):

    manifest = build(docs_folder, _config(n_paraphrase=3), tmp_path / "out", AddsAQuantity())

    assert manifest["exclusions"]["paraphrase_quantity_sequence_changed"] > 0
    assert "paraphrase_anchor_changed" not in manifest["exclusions"]
    assert sum(manifest["produced"]["paraphrased"].values()) == 0


# ============================================================
# MISTRAL BACKEND (no model is loaded)
# ============================================================

def test_import_does_not_load_torch():

    completed = subprocess.run(
        [sys.executable, "-c", "import sys, evalgen.paraphrase; print('torch' in sys.modules)"],
        capture_output=True, text=True, check=True,
    )

    assert completed.stdout.strip() == "False"


@pytest.mark.parametrize("revision", [None, ""])
def test_mistral_requires_explicit_revision(revision):

    with pytest.raises(ValueError, match="explicit revision"):
        MistralParaphraser(revision=revision)


def test_mistral_passes_revision_to_tokenizer_and_model(monkeypatch):

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    calls = []

    class FakeLoader:

        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append((name, kwargs.get("revision")))

            class Model:
                def eval(self):
                    return self

            return Model()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(transformers, "AutoTokenizer", FakeLoader)
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", FakeLoader)
    monkeypatch.setattr(transformers, "BitsAndBytesConfig", lambda **kwargs: kwargs)

    paraphraser = MistralParaphraser(revision="abc123")

    assert calls == [(MISTRAL_MODEL, "abc123"), (MISTRAL_MODEL, "abc123")]
    assert paraphraser.describe()["revision"] == "abc123"


def test_paraphrase_handles_batch_encoding_from_chat_template(monkeypatch):

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    seen = {}

    class Tokenizer:

        eos_token_id = 2

        def apply_chat_template(self, messages, add_generation_prompt=True, **kwargs):
            seen["template_kwargs"] = kwargs
            # transformers 5: a dict-like BatchEncoding, not a tensor.
            return transformers.BatchEncoding({
                "input_ids": torch.tensor([[5, 6, 7]]),
                "attention_mask": torch.tensor([[1, 1, 1]]),
            })

        def decode(self, ids, skip_special_tokens=True):
            seen["decoded"] = ids.tolist()
            return "Per the notes, the cache used 72 KiB per shard."

    class Model:

        device = torch.device("cpu")

        def eval(self):
            return self

        def generate(self, input_ids=None, attention_mask=None, **kwargs):
            assert isinstance(input_ids, torch.Tensor), "generate needs the input_ids tensor"
            seen["generate_kwargs"] = kwargs
            seen["attention_mask"] = attention_mask
            return torch.cat([input_ids, torch.tensor([[11, 12]])], dim=1)

    class Loader:

        def __init__(self, result):
            self.result = result

        def from_pretrained(self, name, **kwargs):
            return self.result

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(transformers, "AutoTokenizer", Loader(Tokenizer()))
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", Loader(Model()))
    monkeypatch.setattr(transformers, "BitsAndBytesConfig", lambda **kwargs: kwargs)

    paraphraser = MistralParaphraser(revision="abc123")
    answer = paraphraser.paraphrase("The cache used 72 KiB per shard.")

    assert answer == "Per the notes, the cache used 72 KiB per shard."
    # Only the tokens generated after the prompt are decoded.
    assert seen["decoded"] == [11, 12]
    assert seen["attention_mask"] is not None
    assert seen["generate_kwargs"]["do_sample"] is False


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("The cache used 72 KiB.\n\nExplanation: ...", "The cache used 72 KiB."),
        ('"The cache used 72 KiB."', "The cache used 72 KiB."),
        ("Rewritten sentence: The cache used 72 KiB.", "The cache used 72 KiB."),
        ("\n\n", ""),
    ],
)
def test_clean_output(raw, expected):

    assert MistralParaphraser.clean_output(raw) == expected


# ============================================================
# GENERATOR INTEGRATION
# ============================================================

def _config(seed=7, n_paraphrase=8):

    return GenerationConfig(
        seed=seed,
        in_scope_quotas=default_quotas(20),
        out_of_scope_quotas=default_quotas(10),
        n_paraphrase=n_paraphrase,
    )


def _items(folder):

    return [json.loads(line) for line in (folder / "items.jsonl").read_text(encoding="utf-8").splitlines()]


def test_paraphrased_items_inherit_label_and_pool(docs_folder, tmp_path):

    manifest = build(docs_folder, _config(), tmp_path / "out", PrefixParaphraser())
    items = _items(tmp_path / "out")
    by_id = {item["id"]: item for item in items}
    paraphrased = [item for item in items if item["gruppo"] == "paraphrased"]

    assert len(paraphrased) == 8
    assert sum(manifest["produced"]["paraphrased"].values()) == 8
    assert manifest["shortfall"]["paraphrased"] == 0
    assert manifest["models"] == {"paraphraser": {"model": "fake-prefix", "revision": "none"}}

    for item in paraphrased:

        source = by_id[item["parafrasi_di"]]

        assert source["gruppo"] == "in_scope"
        assert item["claim"] != source["claim"]
        assert (item["strato"], item["etichetta"], item["pool"]) == (
            source["strato"], source["etichetta"], source["pool"],
        )
        assert sentence_candidate(item["claim"]).quantity.value == \
            sentence_candidate(source["claim"]).quantity.value

    assert len({item["parafrasi_di"] for item in paraphrased}) == 8
    assert all(item["parafrasi_di"] is None for item in items if item["gruppo"] != "paraphrased")


def test_rejected_paraphrases_are_counted(docs_folder, tmp_path):

    manifest = build(docs_folder, _config(), tmp_path / "out", EveryThirdBreaks())

    assert manifest["exclusions"]["paraphrase_anchor_changed"] > 0
    assert sum(manifest["produced"]["paraphrased"].values()) == 8


def test_paraphrase_is_reproducible(docs_folder, tmp_path):

    build(docs_folder, _config(), tmp_path / "a", PrefixParaphraser())
    build(docs_folder, _config(), tmp_path / "b", PrefixParaphraser())

    for name in ("items.jsonl", "manifest.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_n_paraphrase_without_paraphraser_is_an_error(docs_folder, tmp_path):

    with pytest.raises(ValueError, match="paraphraser"):
        build(docs_folder, _config(), tmp_path / "out")


def test_cli_without_revision_skips_the_stratum(docs_folder, tmp_path, capsys):

    from tools.generate_eval import main

    assert main([str(docs_folder), "--seed", "7", "--n-in-scope", "20",
                 "--n-out-of-scope", "10", "--out", str(tmp_path / "out")]) == 0

    assert "paraphrased stratum skipped" in capsys.readouterr().out
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["n_paraphrase"] == 0
