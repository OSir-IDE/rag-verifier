from dataclasses import dataclass, asdict
from typing import Any, Optional


@dataclass
class VerificationResult:
    claim: str

    verdict: str

    evidence: Optional[str] = None

    relation_match: Optional[bool] = None

    target_value: Any = None

    evidence_values: Any = None

    anchor_kind: Optional[str] = None

    decision_stage: Optional[str] = None

    retrieval_score: Optional[float] = None

    confidence: Optional[float] = None

    metadata: Optional[dict] = None


    def to_dict(self):

        return asdict(
            self
        )
