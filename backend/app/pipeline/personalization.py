"""Local, scene-scoped preference and feedback rules for the support pipeline."""
import re

from .state_v2 import detect_wants


SCENE_WORDS = {"exam": r"考研|备考研究生|复试", "career": r"就业|找工作|求职|面试"}
STYLE_WORDS = {
    "short": r"短一点|短一些|短句|简短|写短|只要一句|别.{0,4}写太长",
    "detailed": r"详细|展开|长一点|写长|多写|多解释",
}
# Only offer interchangeable candidates for the two rehearsed boundary tasks.
PAUSE_TOPIC = re.compile(
    r"先.{0,6}(?:不谈|不聊|别问|别催|别聊|别提)|暂(?:时)?不(?:谈|聊)|暂停|"
    r"不要.{0,5}催|别.{0,5}再催"
)
EXTRA_COMMITMENT = re.compile(
    r"再(?:聊|讨论|谈)|明早|明天|后天|下周|周[一二三四五六日天]|周末|月底|"
    r"\d+\s*(?:点|号|月|字)|必须.{0,6}(?:提到|加上)|(?:同时|顺便|还要|记得)(?:告诉|说|提到|加上)"
)


def scene_for(message):
    hits = [scene for scene, pattern in SCENE_WORDS.items() if re.search(pattern, message)]
    return hits[0] if len(hits) == 1 else "general"


def support_choice(req, state, personal):
    """Apply a fallback preference only when the current turn leaves a choice."""
    if (state.risk == "urgent" or state.family_unsafe or state.wants or state.refusals
            or detect_wants(req.message)[0]):
        return None
    if req.support_preference:
        return {"value": req.support_preference, "basis": "session_choice"}
    if personal and "support" in personal.memories:
        return {"value": personal.memories["support"]["value"], "basis": "confirmed_memory"}
    return None


def draft_variants(message, scene):
    if scene not in SCENE_WORDS or not PAUSE_TOPIC.search(message) or EXTRA_COMMITMENT.search(message):
        return {}
    topic = re.search(SCENE_WORDS[scene], message).group()
    times = set(re.findall(r"今晚|今天|这周|这个星期|这几天|现在|暂时", message))
    if len(times) > 1:
        return {}
    timing = next(iter(times), "现在")
    return {
        "detailed": f"关于{topic}的事，我想给自己一点空间，{timing}不谈这个话题。请让这次讨论停在这里。",
        "short": f"我{timing}想先暂停{topic}的话题。",
    }


def rank_drafts(message, candidates, personal):
    style_hits = [style for style, pattern in STYLE_WORDS.items() if re.search(pattern, message)]
    explicit = style_hits[0] if len(style_hits) == 1 else None
    memory = personal.memories.get("draft_style") if personal else None
    preferred = memory["value"] if memory and not style_hits else None
    signals = personal.draft_signals if personal and len(style_hits) < 2 else {}
    for row in candidates:
        signal = signals.get(row["style"])
        row.update(count=signal.count if signal else 0,
                   feedback_score=signal.score if signal and signal.count >= 2 else 0)
    candidates.sort(key=lambda row: (
        row["style"] != (explicit or preferred), -row["feedback_score"],
        row["style"] != "detailed",
    ))
    selected = candidates[0]["style"]
    if selected == explicit:
        basis = "current_request"
    elif selected == preferred:
        basis = "confirmed_memory"
    elif len({row["feedback_score"] for row in candidates}) > 1:
        basis = "feedback"
    else:
        basis = "default"
    return {"selected": selected, "basis": basis, "candidates": candidates}
