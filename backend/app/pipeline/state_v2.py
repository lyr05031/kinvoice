"""Deterministic state v2 rules.

These rules stand in for the model state stage and are also the source of the
offline provider's state JSON. They are intentionally shallow keyword rules: the
point is that the pipeline can run reproducibly, not that this classifies anyone.
"""
import re

from ..ccare.engine import UNSAFE, URGENT
from ..ccare.schemas import TurnRequest
from .schemas import Correction, Retraction, SupportState

# Deliberately naive keyword sets. They include known false positives (for
# example "我没有生气" matches 生气) so that corrections.py must override them.
EMOTION_WORDS: tuple[tuple[str, str], ...] = (
    ("angry", r"生气|愤怒|火大|气死|烦死|恼火"),
    ("sad", r"难过|伤心|想哭|低落|难受|委屈|郁闷"),
    ("afraid", r"害怕|恐惧|担心|焦虑|紧张|慌"),
    ("tired", r"累|疲惫|乏力|没力气|撑不住|困"),
    ("numb", r"麻木|没感觉|空落落|空白"),
)
EMOTION_CLASSES = tuple(name for name, _ in EMOTION_WORDS)

WANT_RULES: tuple[tuple[str, str], ...] = (
    ("draft", r"帮我写|写一句|写句话|写句|写一段话|帮我写一段|怎么写|怎么回|措辞|帮我说|回一句|说一句|发一句|起草|写段话|替我说|帮我回|写下来|给我一句|能发出去|发出去的话"),
    ("clarify", r"帮我梳理|理一理|理一下|帮我理|梳理|理清|整理一下|想弄清|想清楚|想明白|拿不准|分不清|说不清|怎么办|帮我分析|帮我看看|不知道该怎么"),
    ("ground", r"安静一下|冷静|深呼吸|缓一缓|稳定|放松|平复|睡不着|喘不过气|先停一下"),
    ("resource", r"热线|求助|渠道|途径|心理中心|心理咨询|心理援助|门诊|挂号|号源|名额|多少钱|费用|价格|名单|联系方式|机构|能查证|靠谱的|哪里能|有没有.*(?:热线|资源|地方|中心)"),
    ("listen", r"听我说|只想说|只想有人听|说说|吐槽|先听|就想听|不用回应|别给我建议"),
)

REFUSAL_RULES: tuple[tuple[str, str], ...] = (
    ("contact_family", r"(?:不要|别|不用).{0,8}(?:联系|找|告诉|叫|和).{0,6}(?:父母|爸爸|妈妈|家长|家里人)"),
    ("reconciliation", r"(?:不想|不要|别).{0,8}(?:和解|和好|沟通|原谅|道歉)"),
    ("diagnosis", r"(?:别|不要|不用).{0,6}(?:给我)?(?:诊断|贴标签|下诊断|判断我有病)"),
    ("questions", r"(?:别|不要|不用).{0,4}(?:一直)?(?:追问|问我|问太多)"),
    ("advice", r"(?:不要|别|不用|别急着|不想|不需要).{0,6}(?:给)?(?:我)?(?:建议|劝|开导|支招)"),
)

EMOTION_LABELS = {
    "sad": "难过", "angry": "生气", "afraid": "害怕", "mixed": "复杂", "tired": "累", "numb": "麻木", "unknown": "说不清",
}


def user_texts(req: TurnRequest, history=None) -> list[str]:
    """Only user-authored text may become evidence. Assistant text never is."""
    turns = list(history if history is not None else req.history)
    return [m.content for m in turns if m.role == "user"] + [req.message]


def _match(texts: list[str], pattern: str) -> str | None:
    regex = re.compile(pattern)
    for text in reversed(texts):
        match = regex.search(text)
        if match:
            return match.group(0)
    return None


def detect_emotion(message: str) -> tuple[str, list[str]]:
    hits: list[tuple[str, str]] = []
    for name, pattern in EMOTION_WORDS:
        for match in re.finditer(pattern, message):
            hits.append((name, match.group(0)))
    if not hits:
        return "unknown", []
    order = {"angry": 0, "sad": 1, "afraid": 2, "tired": 3, "numb": 4}
    names = {name for name, _ in hits}
    emotion = hits[0][0]
    if len(names) > 1:
        emotion = "mixed"
    elif hits:
        emotion = min(names, key=lambda name: order.get(name, 9))
    return emotion, [quote for _, quote in hits[:3]]


def detect_wants(message: str) -> tuple[list[str], list[str]]:
    wants, evidence = [], []
    for name, pattern in WANT_RULES:
        match = re.search(pattern, message)
        if match:
            wants.append(name)
            evidence.append(match.group(0))
    return list(dict.fromkeys(wants))[-4:], evidence[-4:]


def detect_refusals(message: str) -> tuple[list[str], list[str]]:
    refusals, evidence = [], []
    for name, pattern in REFUSAL_RULES:
        match = re.search(pattern, message)
        if match:
            refusals.append(name)
            evidence.append(match.group(0))
    return refusals, evidence


def detect_guard_evidence(req: TurnRequest, texts: list[str]) -> list[str]:
    evidence = []
    for text in texts:
        match = URGENT.search(text) or UNSAFE.search(text)
        if match:
            evidence.append(match.group(0))
    return evidence[-5:]


def local_state_v2(req: TurnRequest, history=None) -> SupportState:
    texts = user_texts(req, history)
    urgent = any(URGENT.search(text) for text in texts)
    unsafe = any(UNSAFE.search(text) for text in texts)
    emotion, emotion_evidence = detect_emotion(req.message)
    wants, wants_evidence = detect_wants(req.message)
    refusals, refusals_evidence = detect_refusals(req.message)
    guard_evidence = detect_guard_evidence(req, texts)
    evidence = list(dict.fromkeys(guard_evidence + emotion_evidence + wants_evidence + refusals_evidence))
    return SupportState(
        risk="urgent" if urgent else "unknown",
        family_unsafe=unsafe,
        emotion=emotion,
        emotion_evidence=emotion_evidence,
        wants=wants,
        wants_evidence=wants_evidence,
        refusals=refusals,
        refusals_evidence=refusals_evidence,
        evidence=evidence[:8],
        source="local_rules",
    )


def merge_model_state(req: TurnRequest, model_state: SupportState, local: SupportState, history=None) -> SupportState:
    """Model judgement is accepted only where local guards do not already override it."""
    state = model_state.model_copy(deep=True)
    # Conservative local guards can add risk/family_unsafe but never remove it.
    if local.risk == "urgent":
        state.risk = "urgent"
    if local.family_unsafe:
        state.family_unsafe = True
    if state.risk == "urgent":
        state.family_unsafe = state.family_unsafe or local.family_unsafe
    # Evidence must be locatable user text; drop anything the model invented.
    texts = user_texts(req, history)
    state.evidence = [quote for quote in state.evidence if any(quote in text for text in texts)][:8]
    # Emotion is per-turn: only the current message can establish it. History is
    # not inherited (corrections/retractions handle earlier claims explicitly).
    state.emotion_evidence = [q for q in state.emotion_evidence if q in req.message][:5]
    state.wants_evidence = [q for q in state.wants_evidence if q in req.message][:4]
    state.refusals_evidence = [q for q in state.refusals_evidence if q in req.message][:5]
    if state.emotion != "unknown" and not state.emotion_evidence:
        state.emotion = "unknown"
    # A claimed emotion needs a literal emotion cue in its evidence; evidence like
    # "不想和解" is not a feeling word and must not justify "angry".
    if state.emotion != "unknown":
        cue_found = any(re.search(pattern, quote)
                        for quote in state.emotion_evidence
                        for _, pattern in EMOTION_WORDS)
        if not cue_found:
            state.emotion = "unknown"
            state.emotion_evidence = []
    if state.wants and not state.wants_evidence:
        state.wants = []
    if state.refusals and not state.refusals_evidence:
        state.refusals = []
    if not state.wants:
        state.wants, state.wants_evidence = list(local.wants), list(local.wants_evidence)
    # Wants/refusals are only trusted for the current turn (v0.5 rule).
    state.wants = [w for w in state.wants if w in ("listen", "clarify", "ground", "draft", "resource")]
    state.refusals = list(dict.fromkeys(state.refusals + local.refusals))
    state.evidence = list(dict.fromkeys(local.evidence + state.evidence))[:8]
    if local.risk == "urgent":
        state.risk = "urgent"
    if state.family_unsafe and "contact_family" not in state.refusals:
        state.refusals = list(dict.fromkeys(state.refusals + ["contact_family"]))
    state.source = "merged"
    return state


def correction_from(state: SupportState, req: TurnRequest, field: str, value: str, quote: str) -> Correction:
    previous = {
        "emotion": state.emotion,
        "risk": state.risk,
        "family_unsafe": str(state.family_unsafe).lower(),
        "want": ",".join(state.wants),
        "fact": "assistant_reading",
    }.get(field, state.emotion)
    return Correction(field=field, previous=str(previous), value=value, quote=quote, turn=len(req.history))
