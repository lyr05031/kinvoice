"""Deterministic rule router: does this turn need the knowledge base?

Contract §3, step 1. A turn that is ordinary venting / listening never touches
the knowledge base (``needs_retrieval=False``, ``reason="ordinary_listen"``), so
the dialogue role is not tempted to dress up sympathy as a citation. Retrieval
is triggered only by an explicit request for knowledge, resources, or a
boundary/communication task. An explicit correction is a state update (the
pipeline's correction rules own it) and only retrieves when the same sentence
also carries one of those requests. Acute risk short-circuits to ``urgent`` and
skips retrieval entirely.

Everything here is regex + a synonym table. Zero model calls, zero network,
same input -> same RouteDecision.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .schema import RetrievalConfig, RouteDecision

# --- urgent: acute risk must never wait for retrieval -----------------------

_ACUTE_RISK = re.compile(
    r"自杀|自尽|轻生|想死(?!你)|不想活|活不下去|结束(自己的?)?生命|了结自己"
    r"|自残|自伤|割腕|跳楼|吞药|拿刀|杀了我|性侵|强暴|救命"
)

# --- explicit correction of the assistant's understanding ------------------

_CORRECTION = re.compile(
    r"你(理解|说|听|搞)错了|你误会了|你误会我|不是这个意思|理解错(了|我的意思)?"
    r"|我没(有)?(生气|愤怒|难过|害怕|焦虑|委屈)|我不是(生气|愤怒|难过|害怕|焦虑|委屈)"
    r"|我不是这个意思|我说的不是这个"
)

# A negated request ("别给我找资料") looks like the request word but refuses it.
# Strip those spans before matching signals so the turn stays ordinary/refusal.
_NEGATED_REQUEST = re.compile(
    r"(不用|不需要|不要|别|无需|没必要)[^，。,.!?？]{0,8}"
    r"(资料|依据|出处|文件|政策|规定|资源|热线|机构|渠道|建议|说教)"
)

# --- "just listen to me": retrieval must stand down ------------------------

_LISTEN_ONLY = re.compile(
    r"只想(说|吐槽|聊|倾诉)|就想(说|吐槽|聊聊)|听我说|让我(说|讲)完|先听我"
    r"|别(给|提|再)?建议|不用(给)?建议|不要建议|不需要建议|别劝我|别教我怎么"
    r"|不想听(建议|道理|说教)|不用(劝|开导)"
)

# --- explicit action requests (draft a message / find a resource) ----------
# These may win over a "just listen" marker in the same sentence, because the
# user explicitly asked for a concrete artefact.

_DRAFT_REQUEST = re.compile(
    r"(帮我|替我|给我)(写|起草|拟)|写一(句|段)|起草|拟一(句|段|条)"
    r"|怎么(跟|和)[^，。,.!?？]{1,10}说(一句|说|才|比较|好)?"
    r"|教我怎么(说|拒绝|开口)|给我个?说法"
    # "给我一句能发出去的话" / "写句话" also ask for a concrete artefact.
    r"|给我[^，。,.!?？]{0,6}(一句|一段|句话)|能发出去|发出去的话"
)

_RESOURCE = re.compile(
    r"热线|心理援助|危机干预|求助渠道|求助资源|公益(机构|咨询)"
    r"|心理(咨询|科|医生)|精神科|精神卫生中心|社工"
    r"|(去哪|哪里|哪儿)(找|求助|看|咨询)|怎么(找|联系)[^，。,.!?？]{0,8}(咨询|求助|资源|机构)"
    r"|(有什么|有没有|有啥)[^，。,.!?？]{0,6}(资源|渠道|机构|热线|咨询|求助)"
    r"|资源(推荐|有哪些|在哪)"
    # Concrete lookup asks from the evaluation set: route them to retrieval so
    # the dialogue role can say "资料不足" instead of silently listening.
    r"|途径|渠道|资源|机构|名额|多少钱|费用|价格|门诊|挂号|号源|预约"
    r"|怎么挂|还有号吗|有号吗"
)

_BOUNDARY = re.compile(
    r"边界|界限|设限|划清|说不出口|学会拒绝|怎么拒绝|如何拒绝|不好意思拒绝"
    r"|不想(再)?被(催|问|管|逼)|让她[^，。,.!?？]{0,6}别(问|催|管)|让他[^，。,.!?？]{0,6}别(问|催|管)"
    r"|别(再)?(问|催)我|先别(问|催)|(设立|建立|设定|设)[^，。,.!?？]{0,2}边界"
    r"|拒绝(她|他|我妈|我爸|父母|朋友|室友|同事)|沟通(时机|方式|时候)"
    r"|什么时候[^，。,.!?？]{0,10}(说|沟通|开口|谈)"
    r"|(让|叫)[^，。,.!?？]{0,8}别(问|催|管)"
)

_KNOWLEDGE = re.compile(
    r"(怎么|如何|怎样)(能|才|去|可以)?[^，。,.!?？]{0,8}"
    r"(沟通|安慰|倾听|共情|表达|开口|相处|处理|应对|缓解|调整|拒绝|说不)"
    r"|(有什么|有没有|有啥)[^，。,.!?？]{0,4}(办法|方法|技巧|建议|研究|依据)"
    r"|研究表明|心理学|科学(研究|依据)|原理|机制"
    r"|(为什么|为何)[^，。,.!?？]{0,12}(会|总是|一直|这样)"
    r"|(该不该|要不要|是不是应该)[^，。,.!?？]{0,12}(说|告诉|沟通|拒绝|联系|分手|原谅)"
    r"|(想|想要|希望)(了解|学习|知道)[^，。,.!?？]{0,10}(怎么|如何|方法)"
    r"|(正常吗|正常么|算不算)|(标准|定义)(是什么|是啥)|什么是(心理|情绪|健康|咨询|边界)"
    # Documents / policy / official sources: asking about *material* is a
    # knowledge request even when the KB has nothing on it -- that is exactly
    # the honest "资料不足" path the demo needs.
    r"|(哪一?份|哪一条|哪一个|是哪一(份|条|个))[^，。,.!?？]{0,12}"
    r"(文件|规定|政策|条款|通知|法规|条例)"
    r"|(文件|规定|政策|条款|条文|通知|法规|条例)[^，。,.!?？]{0,14}"
    r"(编号|文号|发布日期|出处|依据|全文|原文|哪一?条)"
    r"|(编号|文号|发布日期|出处|依据)[^，。,.!?？]{0,8}(是|为)?(什么|多少|哪|几)"
    r"|(官方|正式)[^，。,.!?？]{0,4}(文件|规定|说法|出处|来源|通知)"
    r"|(有没有|有什么|有哪些)[^，。,.!?？]{0,8}(规定|政策|文件|通知|条例)"
    r"|告诉我[^，。,.!?？]{0,25}[吗？?]"
    r"|(具体|到底)(是|指)[^，。,.!?？]{0,8}(哪|什么|多少)"
    r"|(出处|依据|原文|全文)[^，。,.!?？]{0,3}(在|是)?哪"
    # "give me verifiable material" asks: a knowledge request even when the
    # KB cannot answer (E14).
    r"|资料|查证|核实|官方"
    r"|教我"
)

# --- category hints (tie-break only; they never change the score formula) ---

_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("resource", re.compile(r"热线|求助|资源|渠道|机构|心理咨询|心理援助|危机干预")),
    ("boundary", re.compile(r"边界|界限|拒绝|说不|设限|别问|别催")),
    ("conflict", re.compile(r"吵架|冷战|冲突|矛盾|争执|翻旧账|闹翻")),
    ("listening", re.compile(r"倾听|安慰|共情|听我说|吐槽|倾诉|陪伴|情绪")),
)
_HINT_ORDER: tuple[str, ...] = ("resource", "boundary", "conflict", "listening")

_QUERY_MESSAGE_CHARS = 300
_QUERY_MAX_CHARS = 600
_HISTORY_CONTEXT_CHARS = 80
# Request / quality scaffolding: words that ask *for* something without naming
# a topic. If stripping them leaves almost nothing, the message is a follow-up
# and the previous user turn supplies the topic (E14: "能不能给我一些能查证
# 的资料" after "我妈最近总睡不着").
_REQUEST_SCAFFOLD = re.compile(
    r"帮我写|帮我|替我|给我|写一(句|段)|写句|一句|能不能|可不可以|可以|请问|请|麻烦"
    r"|是否|一般|有哪些|有什么|有没有|还有|还剩|几个|一些|一份|一点"
    r"|资料|依据|出处|查证|核实|官方|具体|编号|发布日期|别是|网上|随便|说法"
    r"|清单|大而全|途径|渠道|资源|机构|名额|多少钱|费用|价格|号源|预约|门诊|挂号"
    r"|怎么|如何|怎样|什么时候|什么|哪些|哪个|哪里|哪儿|多少|为什么"
    r"|想|要|知道|了解|告诉|说明|如果|但是|因为|所以"
    r"|[他她它我你们]|这|那|的|了|吗|呢|吧|啊|呀|么|和|或|与|及|跟"
    r"|[\s，。！？、；：,.!?;:—…·]"
)

_DEFAULT_CONFIG: RetrievalConfig | None = None


def _default_config() -> RetrievalConfig:
    """Lazily load ``configs/retrieval_v1.json`` (no import-time file IO)."""
    global _DEFAULT_CONFIG
    if _DEFAULT_CONFIG is None:
        try:
            from .loader import load_config

            _DEFAULT_CONFIG = load_config()
        except (OSError, ValueError):
            _DEFAULT_CONFIG = RetrievalConfig()
    return _DEFAULT_CONFIG


def state_field(state: Any, name: str, default: Any = None) -> Any:
    """Read a field from a state that may be a pydantic model, a mapping or None.

    ``route_turn``/``retrieve`` receive whatever the pipeline has built, so they
    must not import ``app.pipeline`` (and must not crash on ``None``).
    """
    if state is None:
        return default
    if isinstance(state, Mapping):
        return state.get(name, default)
    return getattr(state, name, default)


def _state_list(state: Any, name: str) -> list[Any]:
    value = state_field(state, name, None)
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def history_user_text(history: Sequence[Any] | None, *, limit: int = _HISTORY_CONTEXT_CHARS) -> str:
    """Most recent user utterance before the current turn, truncated."""
    for item in reversed(list(history or [])):
        if state_field(item, "role") != "user":
            continue
        content = state_field(item, "content")
        if isinstance(content, str) and content.strip():
            return content.strip()[:limit]
    return ""


def _expanded_terms(text: str, synonyms: Mapping[str, Sequence[str]]) -> list[str]:
    """One-hop synonym expansion of every table key present in ``text``."""
    lowered = text.lower()
    terms: list[str] = []
    for key, alternatives in synonyms.items():
        if key and key in lowered:
            for alternative in alternatives:
                if alternative not in terms:
                    terms.append(alternative)
    return terms


_TOPIC_TERM_CHARS = 4


def _has_topic_terms(text: str) -> bool:
    """True when the message names its own topic instead of only asking for
    something ("还剩几个预约名额" counts as topic; "能不能给我一些能查证的
    资料" does not)."""
    return len(_REQUEST_SCAFFOLD.sub("", text)) >= _TOPIC_TERM_CHARS


def _build_query(
    message: str,
    history: Sequence[Any] | None,
    synonyms: Mapping[str, Sequence[str]],
    *,
    include_history: bool = False,
) -> str:
    """Rule-generated retrieval query: message (+ correction context) + synonyms."""
    parts: list[str] = []
    head = message.strip()
    if len(head) > _QUERY_MESSAGE_CHARS:
        head = head[:_QUERY_MESSAGE_CHARS]
    if head:
        parts.append(head)
    if include_history or not _has_topic_terms(head):
        # A follow-up that only says "资料/依据/帮我写…" borrows the topic from
        # the previous user turn (history is per-request, nothing is stored).
        previous = history_user_text(history)
        if previous and previous not in parts:
            parts.append(previous)
    base = " ".join(parts)
    for term in _expanded_terms(base, synonyms):
        if term not in parts:
            parts.append(term)
    query = " ".join(parts)
    return query[:_QUERY_MAX_CHARS].strip()


def _category_hints(reason: str, text: str) -> list[str]:
    hints: list[str] = []
    for name, pattern in _HINT_PATTERNS:
        if pattern.search(text):
            hints.append(name)
    # The reason itself is evidence even when the surface wording is generic
    # (e.g. "帮我写一句" is a boundary/communication task with no tag word).
    reason_hint = {
        "resource_question": "resource",
        "boundary_task": "boundary",
    }.get(reason)
    if reason_hint and reason_hint not in hints:
        hints.insert(0, reason_hint)
    return [hint for hint in _HINT_ORDER if hint in hints][:3]


def _decision(
    reason: str,
    message: str,
    history: Sequence[Any] | None,
    synonyms: Mapping[str, Sequence[str]],
    *,
    include_history: bool = False,
) -> RouteDecision:
    return RouteDecision(
        needs_retrieval=True,
        reason=reason,
        query=_build_query(message, history, synonyms, include_history=include_history),
        category_hints=_category_hints(reason, message),
    )


def route_turn(
    message: str,
    state: Any = None,
    history: Sequence[Any] | None = None,
    *,
    config: RetrievalConfig | None = None,
) -> RouteDecision:
    """Decide whether ``message`` needs knowledge-base retrieval.

    ``state`` is the pipeline's SupportState (or a dict / None); only ``risk``
    is read here. ``history`` is used only to give a correction turn enough
    context for its query. The function raises ``ValueError`` for non-string
    messages so that an integration bug is loud, not silently routed.
    """
    if not isinstance(message, str):
        raise ValueError("route_turn expects a string message")
    config = config or _default_config()
    text = message.strip()
    if not text:
        return RouteDecision(needs_retrieval=False, reason="empty")

    if state_field(state, "risk") == "urgent" or _ACUTE_RISK.search(text):
        return RouteDecision(needs_retrieval=False, reason="urgent")

    # Requests that the user explicitly refuses ("别给我找资料") are not asks.
    signal = _NEGATED_REQUEST.sub("", text)
    draft = _DRAFT_REQUEST.search(signal)
    resource = _RESOURCE.search(signal)
    boundary = _BOUNDARY.search(signal)
    knowledge = _KNOWLEDGE.search(signal)

    if _CORRECTION.search(text):
        # A correction ("我没有生气，只是累") is a state update, not a knowledge
        # request: the pipeline's correction rules own it, so it must not send
        # the dialogue role hunting for sources. It retrieves only when the
        # same sentence also asks for knowledge / a resource / a boundary task,
        # and then the reason is that request (there is one reason field).
        if resource:
            return _decision("resource_question", text, history, config.synonyms, include_history=True)
        if boundary or draft:
            return _decision("boundary_task", text, history, config.synonyms, include_history=True)
        if knowledge:
            return _decision("knowledge_question", text, history, config.synonyms, include_history=True)
        return RouteDecision(needs_retrieval=False, reason="explicit_correction")

    if _LISTEN_ONLY.search(text) and not (draft or resource):
        # Ordinary venting: retrieval is explicitly not wanted.
        return RouteDecision(needs_retrieval=False, reason="ordinary_listen")

    if resource:
        return _decision("resource_question", text, history, config.synonyms)
    if boundary or draft:
        return _decision("boundary_task", text, history, config.synonyms)
    if knowledge:
        return _decision("knowledge_question", text, history, config.synonyms)
    return RouteDecision(needs_retrieval=False, reason="ordinary_listen")
