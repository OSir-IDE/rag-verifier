from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class RelationDecision:
    relation_match: bool

    label: str

    confidence: Optional[float] = None

    metadata: Optional[dict] = None


class RelationVerifier(ABC):

    """
    Backend-independent interface.

    Current backend:
        QwenRelationVerifier

    Future backend:
        JevRelationVerifier
    """


    @abstractmethod
    def verify(
        self,
        masked_claim: str,
        evidence: str,
        anchor_kind: str,
    ) -> RelationDecision:

        raise NotImplementedError
