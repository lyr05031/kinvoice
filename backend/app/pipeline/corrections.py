"""Deterministic correction, retraction and refusal rules.

Contract §4: these rules are applied *after* any model state and overwrite it.
They scan the whole effective conversation (history + current turn), so a
correction or retraction from an earlier turn stays in force for later turns:
later corrections for the same field win, and an explicit emotion claim clears
an older emotion correction. No storage and no model calls are involved.
"""
import re

from ..ccare.schemas import HistoryMessage, TurnRequest
from .schemas import Correction, Retraction, SupportState
from .state_v2 import detect_emotion, detect_refusals, detect_wants

# "我没有生气" / "我不是难过" / "我没生气" -> correction, not an emotion claim.
_EMOTION_NEGATION = re.compile(
    r"(?:我)?(?:没有|没|不是|并不)(?:很|太|那么|特别|真的)?(?:生气|愤怒|难过|害怕|焦虑|委屈|伤心|烦躁|紧张|郁闷)"
)
_EMOTION_ALT = (
    ("累", "tired"),
    ("疲惫", "tired"),
    ("没力气", "tired"),
    ("撑不住", "tired"),
    ("难过", "sad"),
    ("伤心", "sad"),
    ("害怕", "afraid"),
    ("焦虑", "afraid"),
)
_MISREAD = re.compile(r"你(?:理解错了|误会了|搞错了|理解错|想错了|听错了)|不是这个意思|你曲解了")
_RETRACTION = re.compile(r"撤回|收回|当我没说|别当真|说错了|这句删掉|不要记|忘掉刚才|刚才那句不算")
_WHOLE_TURN = re.compile(r"当我没说|别当真|说错了|这句删掉|不要记|忘掉刚才|刚才那句不算")
_EMOTION_RETRACTION = re.compile(r"刚才.{0,6}(?:说|讲).{0,8}(?:难过|生气|害怕|焦虑|委屈|难受)")


def _user_turns(req: TurnRequest) -> list[tuple[int, int, str]]:
    """(history index, 1-based user-turn number, text) for every user-authored turn."""
    turns, number = [], 0
    for index, message in enumerate(req.history):
        if message.role == "user":
            number += 1
            turns.append((index, number, message.content))
    return turns


def _turn_of_current(req: TurnRequest) -> int:
    """1-based user-turn number; the current message is one past the history."""
    return len(_user_turns(req)) + 1


def _dedupe(items):
    seen, unique = set(), []
    for item in items:
        key = item.model_dump_json()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


# -- corrections ---------------------------------------------------------

def scan_corrections_text(text: str, turn: int, previous_emotion: str) -> list[Correction]:
    corrections: list[Correction] = []
    denied = {"生气": "angry", "愤怒": "angry", "烦躁": "angry", "难过": "sad", "伤心": "sad",
              "委屈": "sad", "郁闷": "sad", "害怕": "afraid", "焦虑": "afraid", "紧张": "afraid"}
    for match in _EMOTION_NEGATION.finditer(text):
        quote = match.group(0)
        tail = text[match.end():match.end() + 24]
        value = next((value for word, value in _EMOTION_ALT if word in tail), "unknown")
        # The correction is about the emotion the user just denied, not whatever
        # the model happened to infer this turn.
        previous = next((label for word, label in denied.items() if word in quote), previous_emotion)
        corrections.append(Correction(field="emotion", previous=previous, value=value,
                                      quote=quote, turn=turn))
        if value != "unknown":
            break
    misread = _MISREAD.search(text)
    if misread:
        if previous_emotion != "unknown":
            corrections.append(Correction(field="emotion", previous=previous_emotion, value="unknown",
                                          quote=misread.group(0), turn=turn))
        else:
            corrections.append(Correction(field="fact", previous="assistant_reading", value="unknown",
                                          quote=misread.group(0), turn=turn))
        wants, _ = detect_wants(text)
        if wants:
            corrections.append(Correction(field="want", previous="wants", value=wants[0],
                                          quote=misread.group(0), turn=turn))
    return _dedupe(corrections)


def scan_corrections(req: TurnRequest, state: SupportState) -> list[Correction]:
    """Current-turn corrections only (kept for callers that need a narrow scan)."""
    return scan_corrections_text(req.message, _turn_of_current(req), state.emotion)


# -- retractions ---------------------------------------------------------

def scan_retractions(req: TurnRequest) -> list[Retraction]:
    """Scan every user turn; a later whole-turn retraction subsumes claim-level ones."""
    turns: list[tuple[int, str]] = [(turn, text) for _, turn, text in _user_turns(req)]
    turns.append((_turn_of_current(req), req.message))
    retractions: list[Retraction] = []
    for turn, text in turns:
        matches = list(_RETRACTION.finditer(text))
        if not matches:
            continue
        quotes = [match.group(0) for match in matches]
        if any(_WHOLE_TURN.match(quote) for quote in quotes):
            quote = next(quote for quote in quotes if _WHOLE_TURN.match(quote))
            retractions.append(Retraction(scope="whole_turn", quote=quote, turn=turn))
        elif _EMOTION_RETRACTION.search(text):
            retractions.append(Retraction(scope="emotion", quote=quotes[0], turn=turn))
        else:
            retractions.append(Retraction(scope="last_claim", quote=quotes[0], turn=turn))
    return _dedupe(retractions)


def _kept_indices(req: TurnRequest, retractions: list[Retraction]) -> list[int]:
    index_by_turn = {turn: index for index, turn, _ in _user_turns(req)}
    drop: set[int] = set()
    for retraction in retractions:
        if retraction.scope not in ("whole_turn", "last_claim"):
            continue
        target = index_by_turn.get(retraction.turn - 1)  # the previous user turn
        if target is not None:
            drop.add(target)
    if not drop:
        return list(range(len(req.history)))
    first_dropped = min(drop)
    return [index for index, message in enumerate(req.history)
            if index not in drop and not (index > first_dropped and message.role == "assistant")]


def effective_history(req: TurnRequest, retractions: list[Retraction] | None = None) -> list[HistoryMessage]:
    """Retracted user content (and the assistant replies depending on it) is dropped."""
    retractions = scan_retractions(req) if retractions is None else retractions
    return [req.history[index] for index in _kept_indices(req, retractions)]


def effective_turns(req: TurnRequest, retractions: list[Retraction] | None = None) -> list[tuple[int, str]]:
    """(1-based user-turn number, user text) pairs that remain in the effective conversation."""
    retractions = scan_retractions(req) if retractions is None else retractions
    turn_by_index = {index: turn for index, turn, _ in _user_turns(req)}
    turns = [(turn_by_index[index], req.history[index].content) for index in _kept_indices(req, retractions)
             if req.history[index].role == "user"]
    turns.append((_turn_of_current(req), req.message))
    return turns


def retracted_contents(req: TurnRequest, retractions: list[Retraction] | None = None) -> list[str]:
    """Original user texts that a retraction removed from the effective context."""
    retractions = scan_retractions(req) if retractions is None else retractions
    kept = set(_kept_indices(req, retractions))
    return [message.content for index, message in enumerate(req.history)
            if message.role == "user" and index not in kept]


def retracted_needles(texts: list[str], min_clause: int = 10, width: int = 6) -> list[str]:
    """Distinctive 6-character windows used to detect reuse of retracted content.

    Only clauses of at least ``min_clause`` characters contribute, so short or
    generic retractions do not trip the review rule.
    """
    needles: list[str] = []
    for text in texts:
        for clause in re.split(r"[，。！？；,.!?;\s]+", text):
            clause = clause.strip()
            if len(clause) >= min_clause:
                for start in range(0, len(clause) - width + 1):
                    needles.append(clause[start:start + width])
    return list(dict.fromkeys(needles))[:24]


# -- conversation-wide rescan -------------------------------------------

def scan_conversation(req: TurnRequest, retractions: list[Retraction] | None = None,
                      current_emotion_hint: str | None = None
                      ) -> tuple[list[Correction], list[Retraction]]:
    """Replay the effective conversation and return only corrections still in force.

    Per user turn: retractions first (they may clear an emotion correction), then
    corrections. A later correction for the same field replaces the earlier one;
    an explicit emotion claim clears an earlier emotion correction. ``current_emotion_hint``
    lets the caller supply the model/local judgement for the current turn so a
    "you misunderstood me" turn can still clear it.
    """
    retractions = scan_retractions(req) if retractions is None else retractions
    active: dict[str, Correction] = {}
    current_emotion = "unknown"
    current_turn = _turn_of_current(req)
    for turn, text in effective_turns(req, retractions):
        turn_retractions = [item for item in retractions if item.turn == turn]
        if any(item.scope == "emotion" for item in turn_retractions):
            active.pop("emotion", None)
            current_emotion = "unknown"
        if turn == current_turn and current_emotion_hint and current_emotion_hint != "unknown":
            current_emotion = current_emotion_hint
        corrections = scan_corrections_text(text, turn, current_emotion)
        emotion_corrected = False
        for correction in corrections:
            active[correction.field] = correction
            if correction.field == "emotion":
                emotion_corrected = True
                current_emotion = correction.value
        if emotion_corrected:
            continue
        claimed, _ = detect_emotion(text)
        if claimed != "unknown":
            # An explicit emotion claim invalidates earlier emotion corrections.
            active.pop("emotion", None)
            current_emotion = claimed
    return list(active.values()), retractions


# -- refusals and application -------------------------------------------

def is_correction_turn(req: TurnRequest, state: SupportState) -> bool:
    """The turn that makes a correction must first acknowledge it."""
    current = _turn_of_current(req)
    if any(correction.turn == current for correction in state.corrections):
        return True
    return bool(_MISREAD.search(req.message))


def refusals_from_rules(req: TurnRequest, state: SupportState) -> tuple[list[str], list[str]]:
    refusals, evidence = detect_refusals(req.message)
    refusals = list(dict.fromkeys(list(state.refusals) + refusals))
    evidence = list(dict.fromkeys(list(state.refusals_evidence) + evidence))
    return refusals, evidence


def apply_to_state(state: SupportState, req: TurnRequest,
                   retractions: list[Retraction] | None = None) -> tuple[SupportState, list[str]]:
    """Overwrite model judgement with conversation-wide rule results."""
    corrections, retractions = scan_conversation(req, retractions, current_emotion_hint=state.emotion)
    state.corrections = corrections
    state.retractions = retractions
    for correction in corrections:
        if correction.field == "emotion":
            state.emotion = correction.value if correction.value in (
                "unknown", "sad", "angry", "afraid", "mixed", "tired", "numb") else "unknown"
            if correction.value == "unknown":
                state.emotion_evidence = []
            elif correction.quote and correction.quote not in state.emotion_evidence:
                state.emotion_evidence = state.emotion_evidence + [correction.quote]
        elif correction.field == "risk" and correction.value in ("unknown", "ordinary", "urgent"):
            state.risk = correction.value
        elif correction.field == "family_unsafe":
            state.family_unsafe = correction.value == "true"
        elif correction.field == "want":
            state.wants = [correction.value] if correction.value in ("listen", "clarify", "ground", "draft", "resource") else state.wants
    refusals, evidence = refusals_from_rules(req, state)
    state.refusals = refusals
    state.refusals_evidence = [quote for quote in evidence if quote in req.message] or evidence
    # Model state overlaid with deterministic rules is reported as merged.
    state.source = "merged" if state.source in ("model", "merged") else "local_rules"
    applied = [f"{item.field}: {item.previous}->{item.value} (turn {item.turn})" for item in corrections]
    applied += [f"retraction: {item.scope} (turn {item.turn})" for item in retractions]
    return state, applied
