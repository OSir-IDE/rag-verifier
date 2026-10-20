"""
Default Hugging Face models and the revisions pinned by this
version of the code.

A revision is a commit hash of the model repository. These
are the revisions used by this version of the code; they are
not claimed to match the ones behind historical results.

Override per instance with the `model_name` / `revision`
arguments of CrossEncoderRanker and QwenRelationVerifier.
"""


RANKER_MODEL = (
    "cross-encoder/"
    "mmarco-mMiniLMv2-L12-H384-v1"
)

RANKER_REVISION = (
    "1427fd652930e4ba29e8149678df786c240d8825"
)


QWEN_MODEL = (
    "Qwen/Qwen2.5-7B-Instruct"
)

QWEN_REVISION = (
    "a09a35458c702b33eeacc393d103063234e8bc28"
)


def resolve_revision(
    model_name,
    revision,
    default_model,
    default_revision,
):

    """
    An explicit revision always wins. Otherwise the pinned
    revision applies only to the default model: a different
    model gets None (the repository's default branch).
    """

    if revision is not None:

        return revision


    if model_name == default_model:

        return default_revision


    return None
