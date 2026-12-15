"""Structured output used by the answer follow-up step."""
from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator
from pydantic_core import PydanticCustomError

from .scoring import EvidenceRef, ScoringInput

ProbePurpose = Literal["clarify", "deepen", "check_consistency"]
ProbeText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]


class ProbeProposal(ScoringInput):
    should_probe: bool
    # Offline proposals and stored v7 results predate the cloud classifier.
    answer_state: Literal["off_topic", "exhausted", "complete", "partial", "contradiction"] | None = None
    purpose: ProbePurpose | None = None
    reason: ProbeText
    evidence_refs: list[EvidenceRef] = Field(default_factory=list, max_length=8)
    probe_question: ProbeText | None = None

    @model_validator(mode="after")
    def match_decision(self) -> Self:
        if self.should_probe:
            if self.answer_state in {"off_topic", "exhausted", "complete"}:
                raise PydanticCustomError("state_conflict", "收尾状态不得继续追问", {"field": "answer_state"})
            for field in ("purpose", "probe_question", "evidence_refs"):
                if not getattr(self, field):
                    raise PydanticCustomError("probe_missing", "追问建议缺少 {field}", {"field": field})
        elif self.purpose is not None or self.probe_question is not None:
            field = "purpose" if self.purpose is not None else "probe_question"
            raise PydanticCustomError("probe_unexpected", "收尾建议不得附带 {field}", {"field": field})
        return self
