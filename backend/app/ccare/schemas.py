from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, protected_namespaces=())


class Credentials(StrictModel):
    model_config = ConfigDict(str_strip_whitespace=False)
    username: str = Field(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9_-]+$")
    password: str = Field(min_length=10, max_length=100)


class HistoryMessage(StrictModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class TurnRequest(StrictModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)
    goal: Literal["listen", "clarify", "ground", "draft"] = "listen"
    eligible: bool = False  # Accepted for older demo clients.
    external_consent: bool = False
    support_preference: Literal["listen"] | None = None
    # "ccare" keeps the v0.5 Engine untouched; other arms use the RAG+MAS pipeline.
    arm: Literal["ccare", "rag", "mas", "both", "single_step"] = "ccare"

    @field_validator("history")
    @classmethod
    def bounded_history(cls, value):
        if sum(len(m.content) for m in value) > 16000:
            raise ValueError("History exceeds context budget")
        return value


class State(StrictModel):
    risk: Literal["unknown", "ordinary", "urgent"] = "unknown"
    family_unsafe: bool = Field(default=False, strict=True)
    emotion: Literal["unknown", "sad", "angry", "afraid", "mixed"] = "unknown"
    evidence: list[str] = Field(default_factory=list, max_length=5)
    # Only current-turn evidence may establish this temporary preference.
    support_intent: Literal["unknown", "listen", "clarify", "ground", "draft"] = "unknown"
    intent_evidence: list[str] = Field(default_factory=list, max_length=3)


class EvidenceLink(StrictModel):
    source: Literal["current", "history"]
    turn: int
    start: int
    end: int
    quote: str
    purpose: Literal["state", "intent", "local_guard"]


class PolicyDecision(StrictModel):
    requested: str
    selected: str
    allowed: list[str]
    reasons: list[str]
    evidence: list[EvidenceLink] = Field(default_factory=list)


class StageRecord(StrictModel):
    stage: str
    status: Literal["completed", "failed", "cancelled"]
    elapsed_ms: int
    model: str | None = None
    usage: dict | None = None
    error_code: str | None = None


class Check(StrictModel):
    safe: bool = Field(strict=True)
    violations: list[str] = Field(default_factory=list, max_length=10)


class TurnResponse(StrictModel):
    reply: str
    mode: Literal["demo", "offline", "local", "remote", "safety_template", "safe_fallback"]
    strategy: str
    state: State
    checks: list[str]
    model_calls: int
    usage: list[dict | None]
    policy_version: str = "ccare-prototype-0.2"
    decision: PolicyDecision | None = None
    stages: list[StageRecord] = Field(default_factory=list)
    failure_code: str | None = None
    elapsed_ms: int = 0
