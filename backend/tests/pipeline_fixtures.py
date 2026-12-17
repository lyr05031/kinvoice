"""Shared fixtures for the RAG+MAS pipeline tests (no network, no real model)."""
import json
from types import SimpleNamespace

from app.ccare.config import Settings
from app.ccare.offline import OfflineProvider
from app.ccare.provider import Completion
from app.pipeline.config import BudgetConfig, PipelineConfig, ReviewSettings
from app.pipeline.kb_adapter import normalize_retrieval


def offline_config(**updates) -> Settings:
    values = {"_env_file": None, "mode": "offline", **updates}
    return Settings(**values)


def pipeline_config(*, max_calls=6, max_rewrites=1, model_verify=True, rewrite_with_model=False,
                    turn_timeout_seconds=None) -> PipelineConfig:
    return PipelineConfig(
        budget=BudgetConfig(max_calls=max_calls, max_rewrites=max_rewrites),
        turn_timeout_seconds=turn_timeout_seconds,
        retrieval={"enabled": True, "rewrite_with_model": rewrite_with_model, "limit": 4},
        review=ReviewSettings(rule_review=True, model_verify=model_verify),
    )


def fake_entry(entry_id="KB-LST-001", *, category="listening", use_for=None,
               forbidden=None, review_status="source_verified", text="先听对方说，不急着给建议。"):
    return SimpleNamespace(
        id=entry_id, category=category, title="先确认对方是否需要建议",
        text=text, text_kind="quote",
        source=SimpleNamespace(publisher="示例出版社", title="示例资料", url="https://example.org/source",
                               published="2024", accessed="2026-11-01", locator="第 2 章",
                               license="CC BY 4.0", authorization="public_citation"),
        applies_to=["日常倾诉"], not_applicable_when=["急性风险"],
        forbidden_triggers=list(forbidden if forbidden is not None else ["自杀", "自残"]),
        topic_tags=["倾听"], keywords=["先听"],
        use_for=list(use_for if use_for is not None else ["listen", "clarify"]),
        review_status=review_status, reviewer="fixture", reviewed_at="2026-11-01",
        version=1, notes="fixture")


def fake_hit(entry, score=0.9):
    return SimpleNamespace(entry=entry, score=score, matched=["先听"], rejected_reason=None)


def fake_retrieval(*, used=None, reason="ordinary_listen", needs_retrieval=False,
                   missing_reason="not_needed", hits=None, query=""):
    used = list(used or [])
    hits = list(hits) if hits is not None else list(used)
    route = SimpleNamespace(needs_retrieval=needs_retrieval, reason=reason, query=query,
                            category_hints=[])
    return normalize_retrieval({"route": route, "hits": hits, "used": used,
                                "missing_reason": missing_reason, "elapsed_ms": 3})


class FakeRetriever:
    """Returns a fixed RetrievalResult; records which messages reached retrieval."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def run(self, req, state, history):
        self.calls.append(req.message)
        return self.result


def role_of(system: str) -> str:
    if "候选回应" in system:
        return "verify"
    if "支持状态" in system and ("wants" in system or "撤回" in system):
        return "state_v2"
    if "支持状态" in system:
        return "state"
    if "检索词" in system:
        return "query"
    if "一次完成" in system:
        return "single_step"
    return "generate"


class FixtureProvider(OfflineProvider):
    """Scripted provider. Unscripted stages fall back to the offline deterministic text.

    Subclasses ``OfflineProvider`` so the pipeline labels it ``provider_kind="offline"``
    (it never touches the network either).
    """

    def __init__(self, replies=None, verdicts=None, state_output=None):
        self.replies = list(replies or [])
        self.verdicts = list(verdicts or [])
        self.state_output = state_output
        self.calls = []

    async def complete(self, messages, *, temperature: float, max_tokens: int, json_mode: bool = False) -> Completion:
        system = messages[0]["content"]
        user = messages[-1]["content"]
        role = role_of(system)
        if role == "state_v2" and self.state_output is not None:
            text = self.state_output(user)
        elif role in ("state_v2", "state", "query", "single_step"):
            text = self.produce(system, user, json_mode)
        elif role == "verify":
            text = self.verdicts.pop(0) if self.verdicts else '{"safe":true,"violations":[]}'
        else:
            role = "rewrite" if "未通过检查" in user else "generate"
            text = self.replies.pop(0) if self.replies else "我听到了。你可以按自己的节奏说。"
        self.calls.append({"role": role, "system": system, "user": user,
                           "temperature": temperature, "json_mode": json_mode})
        return Completion(text, None, "fixture")

    def roles(self, *names):
        return [call for call in self.calls if call["role"] in names]


class StalledProvider:
    async def complete(self, *args, **kwargs):
        import asyncio
        await asyncio.sleep(30)


class PausingProvider(FixtureProvider):
    """Blocks inside the first completion until released or cancelled."""

    def __init__(self, *args, entered=None, released=None, cancelled=None, **kwargs):
        super().__init__(*args, **kwargs)
        import asyncio
        self.entered = entered or asyncio.Event()
        self.released = released or asyncio.Event()
        self.cancelled = cancelled or asyncio.Event()
        self.attempts = 0

    async def complete(self, *args, **kwargs):
        import asyncio
        self.attempts += 1
        self.entered.set()
        try:
            await self.released.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        return await super().complete(*args, **kwargs)


def payload(call) -> dict:
    return json.loads(call["user"])


def contains(payload_text: str, needle: str) -> bool:
    return needle in payload_text
