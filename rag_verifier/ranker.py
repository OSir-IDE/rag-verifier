from sentence_transformers import CrossEncoder


class CrossEncoderRanker:

    """
    Evidence ranker based on the same multilingual
    CrossEncoder used in the experiments.

    Important:
        The score is used for RANKING.

    It deliberately does not apply a hard factual
    relevance threshold.
    """


    DEFAULT_MODEL = (
        "cross-encoder/"
        "mmarco-mMiniLMv2-L12-H384-v1"
    )


    def __init__(
        self,
        model_name=None,
        device="cpu",
    ):

        self.model_name = (
            model_name
            or
            self.DEFAULT_MODEL
        )


        self.device = device


        self.model = CrossEncoder(
            self.model_name,
            device=self.device,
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
