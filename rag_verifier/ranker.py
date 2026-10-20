from sentence_transformers import CrossEncoder

from .config import (
    RANKER_MODEL,
    RANKER_REVISION,
    resolve_revision,
)


class CrossEncoderRanker:

    """
    Evidence ranker based on a multilingual CrossEncoder.

    The default model and its pinned revision come from
    config.py: they are the ones used by this version of the
    code, not necessarily the ones used in the experiments.

    Important:
        The score is used for RANKING.

    It deliberately does not apply a hard factual
    relevance threshold.
    """


    DEFAULT_MODEL = RANKER_MODEL

    DEFAULT_REVISION = RANKER_REVISION


    def __init__(
        self,
        model_name=None,
        device="cpu",
        revision=None,
    ):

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


        self.device = device


        self.model = CrossEncoder(
            self.model_name,
            device=self.device,
            revision=self.revision,
        )


    def rank(
        self,
        claim,
        evidence_sentences,
    ):

        if not evidence_sentences:

            return []


        pairs = [
            [
                claim,
                evidence,
            ]

            for evidence
            in evidence_sentences
        ]


        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
        )


        rows = []


        for evidence, score in zip(
            evidence_sentences,
            scores,
        ):

            rows.append({
                "evidence":
                    evidence,

                "score":
                    float(
                        score
                    ),
            })


        rows.sort(
            key=lambda row:
                row[
                    "score"
                ],

            reverse=True,
        )


        for index, row in enumerate(
            rows,
            start=1,
        ):

            row[
                "rank"
            ] = index


        return rows
