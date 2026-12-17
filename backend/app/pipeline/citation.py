"""Rule-based citation verification (contract §4). No model calls.

Deviation (approved by Lead, recorded in the contract's 偏差 section): policy v2
has no ``resource`` action, so an entry whose ``use_for`` contains ``resource`` is
accepted when the retrieval route reason is ``resource_question``. Every other
check still applies: the id must be in this turn's ``used`` set and the entry's
``forbidden_triggers`` must not appear in the current input or state evidence.
"""
import re

from .schemas import CitationCheck, PolicyDecisionV2, SourceCard, SupportState

KB_ID = re.compile(r"KB-[A-Z]{3}-\d{3}")
FORBIDDEN_WINDOW = 200  # characters around a matched trigger, for honest problem codes


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def source_cards(retrieval) -> list[SourceCard]:
    cards = []
    for entry in list(_get(retrieval, "used", []) or []):
        raw = _get(entry, "entry", entry)
        cards.append(SourceCard(
            id=str(_get(raw, "id", "")),
            title=str(_get(raw, "title", "")),
            source_title=str(_get(raw, "source_title", "")),
            category=str(_get(raw, "category", "")),
            text=str(_get(raw, "text", "")),
            publisher=str(_get(raw, "publisher", "")),
            url=str(_get(raw, "url", "")),
            published=str(_get(raw, "published", "")),
            locator=str(_get(raw, "locator", "")),
            license=str(_get(raw, "license", "")),
            authorization=str(_get(raw, "authorization", "")),
            applies_to=list(_get(raw, "applies_to", []) or []),
            not_applicable_when=list(_get(raw, "not_applicable_when", []) or []),
            review_status=str(_get(raw, "review_status", "")),
        ))
    return cards


def check_citations(reply: str, retrieval, state: SupportState, decision: PolicyDecisionV2,
                    current_message: str = "") -> CitationCheck:
    """Every cited KB id must be in this turn's used set and fit the selected use."""
    used = {str(_get(entry, "id", "")): entry for entry in list(_get(retrieval, "used", []) or [])}
    cited = list(dict.fromkeys(KB_ID.findall(reply)))
    input_text = "\n".join([current_message] + state.evidence)
    invalid: list[str] = []
    forbidden: list[str] = []
    problems: list[str] = []

    raw_route = _get(retrieval, "route", {}) or {}
    route_reason = str(_get(raw_route, "reason", "") or "")

    for entry_id in cited:
        if entry_id not in used:
            invalid.append(entry_id)
            problems.append("invalid_id")
            continue
        entry = used[entry_id]
        raw = _get(entry, "entry", entry)
        use_for = list(_get(raw, "use_for", []) or [])
        if use_for and decision.selected not in use_for:
            # Resource entries are only citable for resource questions (policy v2 has
            # no "resource" action: selected is listen|clarify|ground|draft|safety).
            resource_ok = "resource" in use_for and route_reason == "resource_question"
            if not resource_ok:
                invalid.append(entry_id)
                problems.append("wrong_use")

    for entry_id, entry in used.items():
        raw = _get(entry, "entry", entry)
        triggers = [str(item) for item in (_get(raw, "forbidden_triggers", []) or [])]
        hit = [trigger for trigger in triggers if trigger and trigger.lower() in input_text.lower()]
        if hit:
            forbidden.extend(hit)
            if entry_id not in invalid:
                invalid.append(entry_id)
            problems.append("forbidden_trigger")

    problems = list(dict.fromkeys(problems))
    return CitationCheck(
        ok=not invalid and not forbidden,
        cited_ids=cited,
        invalid_ids=list(dict.fromkeys(invalid)),
        forbidden_hits=list(dict.fromkeys(forbidden)),
        problems=problems,
    )
