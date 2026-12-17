"""Response and state schemas for the RAG + multi-role pipeline (contract §4–6).

The models here are a superset of the v0.5 C-CARE schemas: ``PipelineTurnResponse``
inherits ``TurnResponse`` so old fields keep their meaning for the ``ccare`` arm.
Nothing in this module talks to a model or reads user files.
"""
from typing import Literal

from pydantic import Field

from ..ccare.schemas import StrictModel, TurnResponse

Emotion = Literal["unknown", "sad", "angry", "afraid", "mixed", "tired", "numb"]
Want = Literal["listen", "clarify", "ground", "draft", "resource"]
Refusal = Literal["advice", "reconciliation", "contact_family", "diagnosis", "questions"]
Arm = Literal["ccare", "rag", "mas", "both", "single_step"]


class Correction(StrictModel):
    field: Literal["emotion", "risk", "family_unsafe", "want", "fact"]
    previous: str
    value: str
    quote: str
    turn: int = 0


class Retraction(StrictModel):
    scope: Literal["last_claim", "emotion", "whole_turn"]
    quote: str
    turn: int = 0


class SupportState(StrictModel):
    """State v2. Deterministic correction rules overwrite any model judgement."""

    risk: Literal["unknown", "ordinary", "urgent"] = "unknown"
    family_unsafe: bool = False
    emotion: Emotion = "unknown"
    emotion_evidence: list[str] = Field(default_factory=list, max_length=5)
    # Orthogonal wants: a user may ask both to be heard and for a draft.
    wants: list[Want] = Field(default_factory=list, max_length=5)
    wants_evidence: list[str] = Field(default_factory=list, max_length=4)
    refusals: list[Refusal] = Field(default_factory=list, max_length=5)
    refusals_evidence: list[str] = Field(default_factory=list, max_length=5)
    corrections: list[Correction] = Field(default_factory=list, max_length=8)
    retractions: list[Retraction] = Field(default_factory=list, max_length=8)
    evidence: list[str] = Field(default_factory=list, max_length=8)
    source: Literal["local_rules", "model", "merged"] = "local_rules"


class PolicyDecisionV2(StrictModel):
    selected: str
    allowed: list[str]
    required_tasks: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    blocked_actions: list[str] = Field(default_factory=list)
    evidence: list[dict] = Field(default_factory=list)


class SourceCard(StrictModel):
    """Everything the UI needs to render "查看依据" without extra requests."""

    id: str
    title: str
    source_title: str = ""
    category: str
    text: str
    publisher: str = ""
    url: str = ""
    published: str = ""
    locator: str = ""
    license: str = ""
    authorization: str = ""
    applies_to: list[str] = Field(default_factory=list)
    not_applicable_when: list[str] = Field(default_factory=list)
    review_status: str = ""


class CitationCheck(StrictModel):
    ok: bool
    cited_ids: list[str] = Field(default_factory=list)
    invalid_ids: list[str] = Field(default_factory=list)
    forbidden_hits: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)


class RoleRecord(StrictModel):
    role: Literal["retrieval", "dialogue", "review"]
    status: Literal["ok", "skipped", "failed", "rejected", "budget_exhausted"]
    detail: str = ""
    policy_reason: str = ""
    elapsed_ms: int = 0
    calls: int = 0


class RoleMessage(StrictModel):
    """One visible utterance from a role, safe for the chat UI (no reasoning)."""

    role: Literal["retrieval", "dialogue", "review"]
    text: str


class TraceStep(StrictModel):
    """One deterministic step of this turn's decision trace (no model reasoning)."""

    step: Literal["state", "policy", "retrieval", "dialogue", "review", "budget"]
    title: str
    detail: str


class ThinkingStep(StrictModel):
    """Raw provider reasoning content, only when the provider returned it."""

    stage: str
    text: str


class BudgetState(StrictModel):
    max_calls: int
    used_calls: int
    max_rewrites: int
    used_rewrites: int
    stop_reason: str | None = None


class RetrievalRoute(StrictModel):
    """Mirror of ``app.kb.RouteDecision`` so the pipeline can run without the KB module."""

    needs_retrieval: bool = False
    reason: str = "not_needed"
    query: str = ""
    category_hints: list[str] = Field(default_factory=list)


class RetrievalTrace(StrictModel):
    route: RetrievalRoute
    hit_ids: list[str] = Field(default_factory=list)
    used_ids: list[str] = Field(default_factory=list)
    missing_reason: str | None = None
    elapsed_ms: int = 0


class PipelineTurnResponse(TurnResponse):
    """Old C-CARE fields are kept unchanged; new fields are additive."""

    arm: Arm
    provider_kind: Literal["demo", "offline", "local", "remote"] = "offline"
    pipeline_version: str = "rag-mas-1.0"
    state_v2: SupportState
    decision_v2: PolicyDecisionV2
    sources: list[SourceCard] = Field(default_factory=list)
    citation: CitationCheck | None = None
    roles: list[RoleRecord] = Field(default_factory=list)
    role_messages: list[RoleMessage] = Field(default_factory=list)
    decision_trace: list[TraceStep] = Field(default_factory=list)
    thinking: list[ThinkingStep] = Field(default_factory=list)
    budget: BudgetState
    retrieval: RetrievalTrace | None = None
    corrections_applied: list[str] = Field(default_factory=list)
    rewrites: int = 0
    draft_text: str | None = None
    personalization: dict = Field(default_factory=dict)
    feedback: dict | None = None
    stop_reason: str | None = None
