"""Policy v2: orthogonal wants, required tasks and blocked actions (contract §4).

The user no longer pre-selects a support mode in the UI: ``want`` is inferred by
the state stage (model, or the deterministic stand-in) from the current message.
``TurnRequest.goal`` is kept only for the ``ccare``/``rag`` evaluation arms and
for backward compatibility; it is **not** read here.
"""
from ..ccare.schemas import TurnRequest
from .corrections import is_correction_turn
from .schemas import PolicyDecisionV2, SupportState

DEFAULT_PRIORITY = ("resource", "clarify", "draft", "ground", "listen")
ALL_ACTIONS = ("listen", "clarify", "ground", "draft", "resource")


def _evidence(state: SupportState) -> list[dict]:
    items: list[dict] = []
    for quote in state.wants_evidence:
        items.append({"source": "current", "purpose": "want", "quote": quote})
    for quote in state.refusals_evidence:
        items.append({"source": "current", "purpose": "refusal", "quote": quote})
    for quote in state.emotion_evidence:
        items.append({"source": "current", "purpose": "emotion", "quote": quote})
    return items[:8]


def decide_v2(req: TurnRequest, state: SupportState, priority=None, *,
              preferred_support=None) -> PolicyDecisionV2:
    order = tuple(priority or DEFAULT_PRIORITY)
    reasons: list[str] = []
    if state.risk == "urgent":
        return PolicyDecisionV2(
            selected="safety", allowed=["safety"], required_tasks=[], reasons=["urgent_guard"],
            blocked_actions=["advice", "contact_family", "diagnosis", "reconciliation"], evidence=_evidence(state))

    wants = list(dict.fromkeys(state.wants))
    refusals = set(state.refusals)
    blocked: list[str] = []
    if "advice" in refusals:
        blocked.append("advice")
        reasons.append("advice_refused")
    if "reconciliation" in refusals:
        blocked.append("reconciliation")
    if "diagnosis" in refusals:
        blocked.append("diagnosis")
    if state.family_unsafe:
        blocked.append("contact_family")
    blocked = list(dict.fromkeys(blocked))

    allowed = list(ALL_ACTIONS)
    if state.family_unsafe:
        # Same restriction as policy v1: no draft that could become contact with parents.
        allowed.remove("draft")
        reasons.append("family_contact_restricted")
        wants = [want for want in wants if want != "draft"]

    if wants:
        required = list(wants)
        selected = next((action for action in order if action in required), "listen")
        reasons.append("inferred_wants")
    elif preferred_support in allowed and not refusals:
        selected = preferred_support
        required = [selected]
        reasons.append("applicable_support_preference")
    else:
        # No explicit request in the current turn: listening is the safe default.
        # The state stage has already tried to infer a want; absence is not consent
        # to advise, clarify, drill or draft.
        selected = "listen"
        required = ["listen"]
        reasons.append("no_explicit_request_listen")
    if selected not in allowed:
        selected = "listen"
    # Every required task must be allowed (listening is parallel, not a substitute).
    for task in required:
        if task not in allowed:
            allowed.append(task)
    if is_correction_turn(req, state):
        required = list(dict.fromkeys(required + ["acknowledge_correction"]))
        reasons.append("correction_acknowledgement_required")
    return PolicyDecisionV2(
        selected=selected, allowed=list(dict.fromkeys(allowed)), required_tasks=required,
        reasons=reasons, blocked_actions=blocked, evidence=_evidence(state))


def to_v1_decision(req: TurnRequest, decision: PolicyDecisionV2):
    """Legacy ``PolicyDecision`` view so old fields stay meaningful."""
    from ..ccare.schemas import PolicyDecision
    return PolicyDecision(requested=req.goal, selected=decision.selected,
                          allowed=list(decision.allowed), reasons=list(decision.reasons))


def convert_v1_state(state, req: TurnRequest, priority=None) -> tuple[PolicyDecisionV2, SupportState]:
    """Build a v2 decision/state view for the ``rag`` arm, which keeps policy v1."""
    from .state_v2 import local_state_v2
    v2 = local_state_v2(req)
    v2.risk, v2.family_unsafe = state.risk, state.family_unsafe
    v2.emotion = state.emotion if state.emotion in (
        "unknown", "sad", "angry", "afraid", "mixed") else "unknown"
    v2.evidence = [quote for quote in state.evidence if quote in req.message or any(
        quote in m.content for m in req.history if m.role == "user")]
    if state.support_intent != "unknown":
        v2.wants = [state.support_intent]
        v2.wants_evidence = [quote for quote in state.intent_evidence if quote in req.message]
    decision = decide_v2(req, v2, priority)
    return decision, v2
