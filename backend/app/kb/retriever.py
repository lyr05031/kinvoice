"""Deterministic hybrid retrieval over the knowledge base (contract §3).

Scoring, all pure Python, no model and no third-party dependency:

* **keyword score** -- literal matches of an entry's ``keywords`` (weight 1.0),
  ``topic_tags`` (0.5 -- tags are broad labels, so a single generic tag such as
  "学校" must not by itself clear the threshold) and title phrases (0.5)
  against the router's query (original message + synonym expansion). Saturated
  at 2.0 so two solid keyword hits already reach the maximum.
* **cosine score** -- character 2-gram TF-IDF cosine between the query and
  ``title + text + keywords``. Document vectors are built once per knowledge
  base and cached on it, which keeps a 100-entry retrieval in the low
  milliseconds.
* **fusion** -- ``score = 0.6 * keyword + 0.4 * cosine`` (weights configurable
  but must sum to 1.0), plus an optional routing prior: when the router has
  already established that the turn is a boundary/resource task, entries in
  those hinted categories that matched literally get ``category_hint_boost``
  (default 0.25). The prior never invents a hit -- an entry with no keyword
  match is not lifted -- and setting the boost to 0 restores the pure formula.

Filtering is a hard rule, never a judgement call:

* the router's ``category_hints`` scope the candidate pool: a
  ``resource_question`` may only be answered by ``resource`` entries and a
  ``boundary_task`` by ``boundary`` entries (knowledge questions stay
  unrestricted). This is why a definition entry can never be cited as the
  answer to "还有号吗";
* live availability / pricing questions ("还剩几个名额", "一次多少钱") cannot
  be answered from a static KB at all, so the result is ``below_threshold``
  with an empty ``used`` instead of a loosely-related citation;
* entries whose ``source.authorization`` / ``review_status`` are not allowed are
  dropped before they can become a hit (``internal_only`` is never citable);
* entries that literally contain a forbidden trigger, or a "not applicable"
  phrase, in the current turn are kept in ``hits`` with ``rejected_reason`` so
  the trace can show why they were refused, but never enter ``used``;
* entries whose ``use_for`` does not intersect the policy-allowed purposes are
  ``wrong_use``; an empty ``use_for`` means "background only, never quoted".

When nothing usable remains the result says so explicitly: ``no_match``,
``below_threshold`` or ``all_filtered``. It never falls back to "return some
entry anyway".
"""

from __future__ import annotations

import math
import re
from time import perf_counter
from typing import Any, Iterable, Sequence

from .loader import KnowledgeBase
from .router import _expanded_terms, route_turn, state_field
from .schema import (
    Hit,
    KBEntry,
    RetrievalConfig,
    RetrievalResult,
    USE_FOR_VALUES,
)

_KEYWORD_SATURATION = 2.0
_MIN_TERM_CHARS = 2
_TITLE_SPLIT = re.compile(r"[\s，,。．.、；;：:！!？?（）()【】\[\]《》<>/|]+")
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)


# --- index -------------------------------------------------------------------


def _bigrams(text: str) -> list[str]:
    normalised = _NON_WORD.sub("", text.lower())
    if len(normalised) < 2:
        return [normalised] if normalised else []
    return [normalised[position : position + 2] for position in range(len(normalised) - 1)]


class _SearchIndex:
    """Character 2-gram TF-IDF document vectors (pure Python, cached per KB)."""

    def __init__(self, entries: Sequence[KBEntry]) -> None:
        self.size = len(entries)
        documents = [_bigrams(entry.search_text()) for entry in entries]
        document_frequency: dict[str, int] = {}
        for grams in documents:
            for gram in set(grams):
                document_frequency[gram] = document_frequency.get(gram, 0) + 1
        count = len(documents)
        # Smoothed idf; +1 keeps every seen term usable.
        self.idf: dict[str, float] = {
            gram: math.log((count + 1) / (frequency + 1)) + 1.0
            for gram, frequency in document_frequency.items()
        }
        self.vectors: list[dict[str, float]] = [self._vector(grams) for grams in documents]

    def _vector(self, grams: Sequence[str]) -> dict[str, float]:
        if not grams:
            return {}
        counts: dict[str, int] = {}
        for gram in grams:
            counts[gram] = counts.get(gram, 0) + 1
        total = len(grams)
        vector = {
            gram: (frequency / total) * self.idf[gram]
            for gram, frequency in counts.items()
            if gram in self.idf
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if not norm:
            return {}
        return {gram: value / norm for gram, value in vector.items()}

    def query_vector(self, text: str) -> dict[str, float]:
        return self._vector(_bigrams(text))

    def cosine(self, position: int, query: dict[str, float]) -> float:
        document = self.vectors[position]
        if not document or not query:
            return 0.0
        # Iterate the smaller mapping; both are L2-normalised.
        if len(document) > len(query):
            document, query = query, document
        return sum(value * query.get(gram, 0.0) for gram, value in document.items())


def _index_for(kb: KnowledgeBase) -> _SearchIndex:
    cached = getattr(kb, "search_index", None)
    if isinstance(cached, _SearchIndex) and cached.size == len(kb.entries):
        return cached
    index = _SearchIndex(kb.entries)
    try:
        kb.search_index = index
    except AttributeError:  # pragma: no cover - defensive for exotic subclasses
        pass
    return index


# --- keyword score -----------------------------------------------------------


def _title_phrases(title: str) -> list[str]:
    return [chunk for chunk in _TITLE_SPLIT.split(title.lower()) if len(chunk) >= _MIN_TERM_CHARS]


def _keyword_score(
    entry: KBEntry,
    query_lower: str,
    expanded_terms: Sequence[str],
) -> tuple[float, list[str], bool]:
    """Return (score in [0, 1], matched terms, has_strong_evidence).

    A ``topic_tags`` hit is only a *label* hit; it never counts as strong
    evidence by itself, because broad tags ("学校", "情绪") otherwise drag
    unrelated entries over the threshold.
    """
    counted: set[str] = set()
    matched: list[str] = []
    weighted = 0.0
    strong = False

    def add(term: str, weight: float, *, strong_match: bool) -> None:
        nonlocal weighted, strong
        key = term.lower().strip()
        if len(key) < _MIN_TERM_CHARS or key in counted:
            return
        counted.add(key)
        matched.append(key)
        weighted += weight
        if strong_match:
            strong = True

    for keyword in entry.keywords:
        if keyword in query_lower:
            add(keyword, 1.0, strong_match=True)
    for tag in entry.topic_tags:
        if tag in query_lower:
            add(tag, 0.5, strong_match=False)
    title_lower = entry.title.lower()
    for term in expanded_terms:
        if term in title_lower:
            add(term, 0.5, strong_match=True)
    for phrase in _title_phrases(entry.title):
        if phrase in query_lower:
            add(phrase, 0.5, strong_match=True)
    return min(1.0, weighted / _KEYWORD_SATURATION), matched, strong


# --- policy helpers ----------------------------------------------------------


def _literal_hits(terms: Iterable[str], haystack: str) -> list[str]:
    """Literal, lower-cased substring test -- the only 'semantics' allowed."""
    lowered = haystack.lower()
    return [term for term in terms if term and term.lower() in lowered]


def _current_turn_text(message: str, state: Any) -> str:
    """The text that forbidden triggers are checked against: current input plus
    current-turn evidence quotes (never the whole history)."""
    parts = [message]
    evidence = state_field(state, "evidence", None)
    if isinstance(evidence, (list, tuple)):
        parts.extend(str(item) for item in evidence if isinstance(item, str) and item.strip())
    return "\n".join(parts)


def _allowed_purposes(state: Any, purpose: str | None) -> set[str] | None:
    if purpose is not None:
        if purpose not in USE_FOR_VALUES:
            raise ValueError(f"unknown purpose {purpose!r}; expected one of {USE_FOR_VALUES}")
        return {purpose}
    wants = state_field(state, "wants", None)
    if isinstance(wants, (list, tuple)):
        allowed = {item for item in wants if item in USE_FOR_VALUES}
        if allowed:
            return allowed
    intent = state_field(state, "support_intent", None)
    if intent in USE_FOR_VALUES:
        return {intent}
    return None


def _allowed_authorizations(
    config: RetrievalConfig,
    override: set[str] | None,
) -> set[str]:
    known = {"public_citation", "permission_needed", "internal_only"}
    if override is None:
        allowed = set(config.allowed_authorization)
    else:
        unknown = set(override) - known
        if unknown:
            raise ValueError(f"unknown authorization values: {sorted(unknown)}")
        allowed = set(override)
    if "internal_only" in allowed:
        # A hard contract rule, not a preference: internal-only sources are
        # never citable, whatever a caller passes.
        raise ValueError("authorization 'internal_only' can never be citable (contract §2)")
    if not allowed:
        raise ValueError("no authorization is allowed; retrieval would be pointless")
    return allowed


def _matches_volatile(message: str, patterns: Sequence[str]) -> bool:
    lowered = message.lower()
    return any(pattern and pattern in lowered for pattern in patterns)


# The router already knows which kind of source the turn needs. Restrict the
# candidate pool accordingly so a generic keyword cannot answer a resource
# question with, say, a definition entry from another category (E26).
_CATEGORY_SCOPE: dict[str, tuple[str, ...]] = {
    "resource_question": ("resource",),
    "boundary_task": ("boundary",),
}


def _category_scope(route) -> set[str] | None:
    categories = _CATEGORY_SCOPE.get(route.reason)
    return set(categories) if categories else None


def _elapsed_ms(started: float) -> int:
    return max(0, int(round((perf_counter() - started) * 1000)))


def _sort_key(route, hit: Hit) -> tuple:
    hinted = 0 if hit.entry.category in route.category_hints else 1
    return (-hit.score, hinted, hit.entry.id)


# --- public API --------------------------------------------------------------


def retrieve(
    message: str,
    state: Any,
    history: Sequence[Any] | None,
    kb: KnowledgeBase,
    config: RetrievalConfig | None = None,
    *,
    purpose: str | None = None,
    allow_unreviewed: bool = False,
    allowed_authorization: set[str] | None = None,
    score_adjustments: dict[str, float] | None = None,
) -> RetrievalResult:
    """Retrieve citable knowledge for one turn. Zero model calls by design.

    Parameters beyond the contract signature are optional and only widen or
    narrow the policy filters; the five positional arguments behave exactly as
    specified in contract §3.

    ``purpose`` (``listen|clarify|ground|draft|resource``) overrides the
    ``use_for`` policy. When omitted it is derived from ``state.wants`` /
    ``state.support_intent``; with no policy signal, ``use_for`` is not
    intersected but empty-``use_for`` entries still never enter ``used``.

    The returned ``elapsed_ms`` is wall-clock time for this call, excluding the
    one-off TF-IDF index build (which is cached on the ``KnowledgeBase``).
    """
    if kb is None:
        raise ValueError("retrieve requires a KnowledgeBase")
    config = config or RetrievalConfig()
    started = perf_counter()
    route = route_turn(message, state, history, config=config)
    if not route.needs_retrieval:
        # Ordinary venting / urgent / empty: do not even build the index.
        return RetrievalResult(
            route=route,
            hits=[],
            used=[],
            missing_reason="not_needed",
            elapsed_ms=_elapsed_ms(started),
        )

    purposes = _allowed_purposes(state, purpose)
    authorizations = _allowed_authorizations(config, allowed_authorization)
    review_statuses = (
        {"unreviewed", "source_verified", "expert_reviewed"}
        if allow_unreviewed
        else set(config.allowed_review_status)
    )
    if _matches_volatile(message, config.volatile_patterns):
        # Live availability / pricing ("还剩几个名额", "一次多少钱", "还有号吗")
        # is not in any static, source-verified KB. Answering from a loosely
        # related entry would be fabrication, so report insufficient sources.
        return RetrievalResult(
            route=route,
            hits=[],
            used=[],
            missing_reason="below_threshold",
            elapsed_ms=_elapsed_ms(started),
        )
    current_text = _current_turn_text(message, state)
    query_text = route.query or message.strip()
    query_lower = query_text.lower()
    expanded = _expanded_terms(query_text, config.synonyms)

    index = _index_for(kb)
    query_vector = index.query_vector(query_text)

    # 1) score every entry; threshold. Scoring before filtering keeps the
    #    missing_reason honest ("all_filtered" only when something looked good).
    hinted = set(route.category_hints)
    scope = _category_scope(route)
    scored: list[tuple[float, KBEntry, list[str]]] = []
    for position, entry in enumerate(kb.entries):
        if scope is not None and entry.category not in scope:
            continue
        keyword, matched, strong = _keyword_score(entry, query_lower, expanded)
        cosine = index.cosine(position, query_vector)
        if not strong and cosine < config.tag_only_min_cosine:
            # A broad topic tag alone is not citable evidence.
            continue
        score = config.keyword_weight * keyword + config.cosine_weight * cosine
        if keyword > 0.0 and config.category_hint_boost and entry.category in hinted:
            # Router-known task type is a prior, not evidence: only literal
            # matches are lifted, so the KB still cannot fabricate relevance.
            score += config.category_hint_boost
        score = round(min(1.0, max(0.0, score)), config.score_digits)
        if score < config.min_score:
            continue
        scored.append((score, entry, matched))

    # 2) deterministic order: score, then category-hint, then id.
    scored.sort(
        key=lambda row: (
            -row[0],
            0 if row[1].category in hinted else 1,
            row[1].id,
        )
    )

    # 3) hard policy filter (never exposed as a hit) + contextual rejections.
    candidates: list[Hit] = []
    for score, entry, matched in scored:
        if entry.source.authorization not in authorizations:
            continue
        if entry.review_status not in review_statuses:
            continue
        rejected = None
        if _literal_hits(entry.forbidden_triggers, current_text):
            rejected = "forbidden_trigger"
        elif config.filter_not_applicable and _literal_hits(entry.not_applicable_when, current_text):
            rejected = "not_applicable"
        elif not entry.use_for:
            rejected = "wrong_use"
        elif purposes is not None and not (set(entry.use_for) & purposes):
            rejected = "wrong_use"
        candidates.append(
            Hit(entry=entry, score=score, matched=matched, rejected_reason=rejected)
        )

    citable = [hit for hit in candidates if hit.rejected_reason is None]
    if score_adjustments:
        citable.sort(key=lambda hit: -(hit.score + score_adjustments.get(hit.entry.id, 0)))
    used = citable[:config.limit]
    if not kb.entries:
        missing_reason = "no_match"
    elif not scored:
        missing_reason = "below_threshold"
    elif not used:
        missing_reason = "all_filtered"
    else:
        missing_reason = None

    # 4) hits: the transparency view. Kept small, always a superset of `used`.
    head = candidates[: config.max_hits]
    head_ids = {hit.entry.id for hit in head}
    extra_used = [hit for hit in used if hit.entry.id not in head_ids]
    hits = sorted(head + extra_used, key=lambda hit: _sort_key(route, hit))

    return RetrievalResult(
        route=route,
        hits=hits,
        used=used,
        missing_reason=missing_reason,
        elapsed_ms=_elapsed_ms(started),
    )
