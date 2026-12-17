"""Tolerant bridge to ``app.kb`` (owned by retrieval-dev) plus a rule fallback.

The pipeline must be runnable before the KB module lands, so imports are lazy:
a missing module, missing data file or failing retrieve call degrades to a
deterministic rule router that reports ``missing_reason`` honestly instead of
inventing sources.
"""
from dataclasses import dataclass, field
from pathlib import Path
import re
from time import perf_counter

from ..ccare.schemas import TurnRequest
from .schemas import RetrievalRoute

BACKEND = Path(__file__).resolve().parents[2]
DEFAULT_KB_PATH = BACKEND / "data" / "kb" / "kb_v1.jsonl"
DEFAULT_RETRIEVAL_CONFIG = BACKEND.parent / "configs" / "retrieval_v1.json"

# Conservative fallback routing: ordinary venting is not a knowledge question.
RETRIEVAL_HINTS = re.compile(
    r"资料|依据|研究|数据|证据|来源|热线|求助|资源|指南|手册|方法|技巧|边界|拒绝|说不|"
    r"怎么(?:沟通|表达|拒绝|跟|和)|正常吗|是不是(?:抑郁|焦虑)|该不该|能不能推荐|有什么办法|辅导"
)


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class UsedEntry:
    id: str
    title: str = ""
    source_title: str = ""
    category: str = ""
    text: str = ""
    publisher: str = ""
    url: str = ""
    published: str = ""
    locator: str = ""
    license: str = ""
    authorization: str = ""
    applies_to: list[str] = field(default_factory=list)
    not_applicable_when: list[str] = field(default_factory=list)
    review_status: str = ""
    use_for: list[str] = field(default_factory=list)
    forbidden_triggers: list[str] = field(default_factory=list)


@dataclass
class RetrievalView:
    route: RetrievalRoute
    hit_ids: list[str] = field(default_factory=list)
    used: list[UsedEntry] = field(default_factory=list)
    missing_reason: str | None = None
    elapsed_ms: int = 0
    match_scores: dict[str, float] = field(default_factory=dict)

    @property
    def used_ids(self) -> list[str]:
        return [entry.id for entry in self.used]


def _entry_from(obj) -> UsedEntry:
    source = _get(obj, "source", {}) or {}
    return UsedEntry(
        id=str(_get(obj, "id", "") or ""),
        title=str(_get(obj, "title", "") or ""),
        source_title=str(_get(source, "title", "") or ""),
        category=str(_get(obj, "category", "") or ""),
        text=str(_get(obj, "text", "") or ""),
        publisher=str(_get(source, "publisher", "") or ""),
        url=str(_get(source, "url", "") or ""),
        published=str(_get(source, "published", "") or ""),
        locator=str(_get(source, "locator", "") or ""),
        license=str(_get(source, "license", "") or ""),
        authorization=str(_get(source, "authorization", "") or ""),
        applies_to=list(_get(obj, "applies_to", []) or []),
        not_applicable_when=list(_get(obj, "not_applicable_when", []) or []),
        review_status=str(_get(obj, "review_status", "") or ""),
        use_for=list(_get(obj, "use_for", []) or []),
        forbidden_triggers=[str(item) for item in (_get(obj, "forbidden_triggers", []) or [])],
    )


def normalize_retrieval(result) -> RetrievalView:
    """Accept RetrievalResult objects or plain dicts (fixtures) without hard coupling."""
    raw_route = _get(result, "route", {}) or {}
    route = RetrievalRoute(
        needs_retrieval=bool(_get(raw_route, "needs_retrieval", False)),
        reason=str(_get(raw_route, "reason", "not_needed") or "not_needed"),
        query=str(_get(raw_route, "query", "") or ""),
        category_hints=list(_get(raw_route, "category_hints", []) or []),
    )
    hits = list(_get(result, "hits", []) or [])
    used_raw = list(_get(result, "used", []) or [])
    hit_ids = []
    for hit in hits:
        entry = _get(hit, "entry", hit)
        entry_id = _get(entry, "id", "")
        if entry_id:
            hit_ids.append(str(entry_id))
    used = []
    scores = {}
    for hit in used_raw:
        entry = _get(hit, "entry", hit)
        used.append(_entry_from(entry))
        if (score := _get(hit, "score")) is not None:
            scores[used[-1].id] = float(score)
    return RetrievalView(
        route=route,
        hit_ids=hit_ids,
        used=used,
        match_scores=scores,
        missing_reason=_get(result, "missing_reason"),
        elapsed_ms=int(_get(result, "elapsed_ms", 0) or 0),
    )


def fallback_route(req: TurnRequest, state) -> RetrievalRoute:
    if getattr(state, "risk", "unknown") == "urgent":
        return RetrievalRoute(needs_retrieval=False, reason="urgent", query="")
    if RETRIEVAL_HINTS.search(req.message):
        return RetrievalRoute(needs_retrieval=True, reason="knowledge_question", query=req.message[:80])
    return RetrievalRoute(needs_retrieval=False, reason="ordinary_listen", query="")


def fallback_retrieval(req: TurnRequest, state, *, reason: str) -> RetrievalView:
    route = fallback_route(req, state)
    if not route.needs_retrieval:
        return RetrievalView(route=route, missing_reason="not_needed")
    return RetrievalView(route=route, missing_reason=reason)


def load_knowledge_base(path: Path | None = None):
    """Load the KB through the contract API; ``None`` when it is not available yet."""
    try:
        from app.kb import load_kb  # type: ignore
    except Exception:
        return None
    target = Path(path or DEFAULT_KB_PATH)
    if not target.exists():
        return None
    try:
        return load_kb(target)
    except Exception:
        return None


def load_retrieval_config(path: Path | None = None):
    """Load ``RetrievalConfig`` from whichever module retrieval-dev places it in."""
    config_cls = None
    for module_name in ("app.kb", "app.kb.config", "app.kb.retriever"):
        try:
            module = __import__(module_name, fromlist=["RetrievalConfig"])
            config_cls = getattr(module, "RetrievalConfig", None)
            if config_cls is not None:
                break
        except Exception:
            continue
    if config_cls is None:
        return None
    target = Path(path or DEFAULT_RETRIEVAL_CONFIG)
    try:
        import json
        data = json.loads(target.read_text("utf-8"))
        return config_cls.model_validate(data)
    except Exception:
        return None


class RetrieverAdapter:
    """Calls ``app.kb.retrieve`` when the contract module exists, else rule fallback."""

    def __init__(self, kb, retrieval_config=None):
        self.kb = kb
        self.retrieval_config = retrieval_config if retrieval_config is not None else load_retrieval_config()
        self._retrieve = None
        try:
            from app.kb import retrieve  # type: ignore
            self._retrieve = retrieve
        except Exception:
            self._retrieve = None

    def available(self) -> bool:
        return bool(self.kb is not None and self._retrieve is not None and self.retrieval_config is not None)

    def run(self, req: TurnRequest, state, history, **options) -> RetrievalView:
        started = perf_counter()
        if self.kb is None or self._retrieve is None or self.retrieval_config is None:
            return fallback_retrieval(req, state, reason="kb_unavailable")
        try:
            result = self._retrieve(req.message, state, [m.model_dump() for m in history], self.kb, self.retrieval_config, **options)
            view = normalize_retrieval(result)
        except Exception:
            return fallback_retrieval(req, state, reason="retrieval_failed")
        if view.elapsed_ms <= 0:
            view.elapsed_ms = round((perf_counter() - started) * 1000)
        return view


def kb_stats(kb) -> tuple[int, int]:
    """(entries, source_verified) for /ping; tolerant of contract object shapes."""
    entries = list(_get(kb, "entries", []) or []) if kb is not None else []
    verified = sum(1 for entry in entries if str(_get(entry, "review_status", "")) in ("source_verified", "expert_reviewed"))
    return len(entries), verified
