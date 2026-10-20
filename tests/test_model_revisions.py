import pytest

from rag_verifier import config


CUSTOM_REVISION = "0123456789abcdef0123456789abcdef01234567"


# ============================================================
# RESOLUTION RULE
# ============================================================

@pytest.mark.parametrize(
    "model_name, revision, expected",
    [
        ("default/model", None, "pinned"),
        ("default/model", "explicit", "explicit"),
        ("other/model", None, None),
        ("other/model", "explicit", "explicit"),
    ],
)
def test_resolve_revision(model_name, revision, expected):

    assert config.resolve_revision(
        model_name,
        revision,
        "default/model",
        "pinned",
    ) == expected


# ============================================================
# CROSS-ENCODER RANKER
# ============================================================

class _FakeCrossEncoder:

    calls = []

    def __init__(self, model_name, **kwargs):

        _FakeCrossEncoder.calls.append({"model_name": model_name, **kwargs})


@pytest.fixture
def fake_cross_encoder(monkeypatch):

    ranker = pytest.importorskip("rag_verifier.ranker")

    _FakeCrossEncoder.calls = []
    monkeypatch.setattr(ranker, "CrossEncoder", _FakeCrossEncoder)

    return ranker


def test_ranker_uses_pinned_revision_by_default(fake_cross_encoder):

    fake_cross_encoder.CrossEncoderRanker()

    assert _FakeCrossEncoder.calls == [{
        "model_name": config.RANKER_MODEL,
        "device": "cpu",
        "revision": config.RANKER_REVISION,
    }]


def test_ranker_revision_can_be_overridden(fake_cross_encoder):

    ranker = fake_cross_encoder.CrossEncoderRanker(revision=CUSTOM_REVISION)

    assert ranker.revision == CUSTOM_REVISION
    assert _FakeCrossEncoder.calls[0]["revision"] == CUSTOM_REVISION


def test_ranker_custom_model_is_not_given_the_default_revision(fake_cross_encoder):

    fake_cross_encoder.CrossEncoderRanker(model_name="other/cross-encoder")

    assert _FakeCrossEncoder.calls[0]["revision"] is None


# ============================================================
# QWEN RELATION VERIFIER
# ============================================================

class _FakeModel:

    def eval(self):

        return self


class _FakeAutoTokenizer:

    calls = []

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):

        cls.calls.append({"model_name": model_name, **kwargs})

        return object()


class _FakeAutoModel:

    calls = []
    reject_dtype = False

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):

        cls.calls.append({"model_name": model_name, **kwargs})

        # Older transformers only know torch_dtype.
        if cls.reject_dtype and "dtype" in kwargs:
            raise TypeError("unexpected keyword argument 'dtype'")

        return _FakeModel()


@pytest.fixture
def fake_qwen(monkeypatch):

    qwen = pytest.importorskip("rag_verifier.qwen_relation")

    _FakeAutoTokenizer.calls = []
    _FakeAutoModel.calls = []
    _FakeAutoModel.reject_dtype = False

    monkeypatch.setattr(qwen.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qwen, "AutoTokenizer", _FakeAutoTokenizer)
    monkeypatch.setattr(qwen, "AutoModelForCausalLM", _FakeAutoModel)
    monkeypatch.setattr(qwen, "BitsAndBytesConfig", lambda **kwargs: kwargs)

    return qwen


def test_qwen_uses_pinned_revision_for_tokenizer_and_model(fake_qwen):

    verifier = fake_qwen.QwenRelationVerifier()

    assert verifier.revision == config.QWEN_REVISION
    assert _FakeAutoTokenizer.calls[0]["model_name"] == config.QWEN_MODEL
    assert _FakeAutoTokenizer.calls[0]["revision"] == config.QWEN_REVISION
    assert [call["revision"] for call in _FakeAutoModel.calls] == [
        config.QWEN_REVISION,
    ]


def test_qwen_revision_can_be_overridden(fake_qwen):

    fake_qwen.QwenRelationVerifier(revision=CUSTOM_REVISION)

    assert _FakeAutoTokenizer.calls[0]["revision"] == CUSTOM_REVISION
    assert _FakeAutoModel.calls[0]["revision"] == CUSTOM_REVISION


def test_qwen_torch_dtype_fallback_keeps_revision(fake_qwen):

    _FakeAutoModel.reject_dtype = True

    fake_qwen.QwenRelationVerifier()

    assert [call["revision"] for call in _FakeAutoModel.calls] == [
        config.QWEN_REVISION,
        config.QWEN_REVISION,
    ]
    assert "torch_dtype" in _FakeAutoModel.calls[1]
