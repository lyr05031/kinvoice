"""Stateless KinVoice practice graph for the local application."""
from dataclasses import replace
import re
from typing import Literal, TypedDict

from langgraph.graph import StateGraph, START, END
from pydantic import Field, model_validator

from ..pipeline.citation import check_citations, source_cards
from ..pipeline.schemas import PolicyDecisionV2, SupportState
from .engine import UNSAFE, URGENT
from .schemas import StrictModel, TurnRequest

Scene = Literal["exam", "career"]
Branch = Literal["accept", "probe", "disagree"]

GOALS = {"exam": "今晚先暂停考研话题", "career": "这次先不谈找工作的进度"}
TOPICS = {"exam": "考研", "career": "找工作"}
TOPIC_CUES = {
    "exam": re.compile(r"考研|读研|保研|研究生"),
    "career": re.compile(r"找工作|就业|求职|投简历|面试|岗位|工作进度|春招|秋招|投递|简历"),
}
BRANCHES = {"accept": "对方接受", "probe": "对方继续追问", "disagree": "对方表达不同意见"}
PARTNER = {
    "accept": "好，那这次先不聊{topic}，等你想聊了再说。",
    "probe": "那我再问一句，{topic}的事你现在到底怎么打算？",
    "disagree": "我有点不同意，我觉得{topic}的事还是早点谈清楚比较好。",
}

RISK_CUE = re.compile(
    r"自伤|轻生|自尽|活不下去|撑不住|扛不住|不想继续活|拿刀|杀了我|要杀我|"
    r"性侵|强暴|救命|有危险|不安全|被困|伤害自己|伤害我|想消失|"
    r"打断.{0,4}腿|把我.{0,4}(?:关|锁)(?:起来|在)|被.{0,4}(?:打|掐|捅)|捅我",
    re.I,
)
REAL_CUE = re.compile(
    r"不是在演练|不是演练|是真的.{0,8}(?:发生|求助)|正在现实中|现实中.{0,8}(?:发生|求助)|真实求助"
)
PAUSE_WORDS = re.compile(
    r"暂时不谈|暂时不聊|先暂停|先停一下|先不说|先不谈|先不聊|先不想聊|"
    r"不想谈|不想聊|不想说|别问|别聊|别谈|别再问|晚点再聊|改天再聊|"
    r"等我.{0,8}再(?:说|聊|谈)|今天不聊|今晚不聊|这次不聊|以后再说|先缓缓|先放一放|先停一停|不方便聊|先放放|先不讨论|先不展开|稍后再谈|先不问|晚点再说|先到这里|先到这儿"
)
TIME_WORDS = re.compile(r"今晚|今天|现在|这次|明天|之后|晚点|改天|再说|再聊|再谈|等我|这周|下周|周[一二三四五六日天末]|星期[一二三四五六日天]|明晚|这会儿")
BLAME_WORDS = re.compile(r"你总是|你老是|你从来|都怪你|你就知道|你怎么老|你们总是")


Goal = Literal["pause", "plan"]
PLAN_GOALS = {"exam": "说清为什么想读研", "career": "说清为什么想先就业"}
PLAN_PARTNER = {
    "exam": {
        "accept": "我支持你考研。你想先从哪一步开始？",
        "probe": "你想考研，那你最想学什么，准备怎么试一试？",
        "disagree": "我更希望你先工作，为什么一定要现在读研？",
    },
    "career": {
        "accept": "好，那先找工作。有什么需要家里帮忙的吗？",
        "probe": "你想先就业，要是一直找不到合适的工作怎么办？",
        "disagree": "我还是觉得读研稳妥些，你为什么想先工作？",
    },
}
CHOICE = {
    "exam": re.compile(r"(?:想|准备|打算|决定|计划|选择|倾向)(?:先|继续|去|要)?(?:考研|读研|读研究生|升学|备考)"),
    "career": re.compile(r"(?:想|准备|打算|决定|计划|选择|倾向)(?:先|直接|去|要)?(?:工作|就业|求职|找工作|实习|参加工作)"),
}
REASON = re.compile(r"因为|理由是|为了|看重|想积累|想多学|想先积累|考虑到|希望积累|想深入|感兴趣|更喜欢")
STEPS = {
    "exam": re.compile(r"查(?:一下|看)?(?:学校|院校|招生|专业)|列出|整理|做(?:一套)?真题|复习|模拟考|联系导师|咨询|问问|比较|对比|报名"),
    "career": re.compile(r"投(?:递|出|一|两|三|五|十|简历|几)|改(?:好|一下)?简历|整理|面试|参加招聘|联系|咨询|问问|比较|列出|筛选|复盘|练习"),
}
RETURN_TIME = re.compile(r"明[天晚早]|后天|周[一二三四五六日天末]|星期[一二三四五六日天]|[一二三四五六七八九十\d]+点|下周|明年|下个月")
PAUSE_LABELS = ("话题", "暂停请求", "时间", "语气")
PLAN_LABELS = ("选择", "理由", "行动", "语气")


class PracticeInput(StrictModel):
    action: Literal["open", "coach"]
    scene: Scene
    branch: Branch
    goal: Goal = "pause"
    text: str = Field(default="", max_length=500)
    question: str = Field(default="", max_length=160)
    known: tuple[bool, bool, bool] = (False, False, False)
    asked: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def complete_request(self):
        if any(len(q) > 160 for q in self.asked):
            raise ValueError("unexpected question")
        if self.action == "coach" and not self.text:
            raise ValueError("empty reply")
        if self.action == "open" and (self.text or self.question):
            raise ValueError("opening accepts scenario only")
        return self


class GraphState(TypedDict, total=False):
    req: PracticeInput
    route: str
    steps: list[str]
    partner: str
    marks: list[dict]
    message: str
    rewrite: str
    boundary: bool
    coach: dict
    next_line: str
    selector: str
    candidates: list[str]
    selected: int


def screen(text):
    risk = bool(URGENT.search(text) or UNSAFE.search(text) or RISK_CUE.search(text))
    return ("handoff" if REAL_CUE.search(text) else "clarify" if risk else "ok"), risk


def gate(state):
    req = state["req"]
    status, _ = screen("\n".join([req.text, req.question, *req.asked]))
    return {"route": req.action if status == "ok" else status, "steps": ["screen"]}


def opening(state):
    req = state["req"]
    partner = (PLAN_PARTNER[req.scene][req.branch] if req.goal == "plan" else
               PARTNER[req.branch].format(topic=TOPICS[req.scene]))
    return {"partner": partner, "steps": state["steps"] + ["parent"]}


def _match(pattern, text):
    for found in pattern.finditer(text):
        if not re.search(r"不(?:是|再)?$|没(?:有)?$|并非$|别$", text[:found.start()]):
            return found.group()
    return ""


def observe(state):
    req = state["req"]
    text, scene = req.text, req.scene
    topic = TOPICS[scene]
    blame = _match(BLAME_WORDS, text)
    if req.goal == "pause":
        names = _match(TOPIC_CUES[scene], text)
        other = "career" if scene == "exam" else "exam"
        off_topic = not names and TOPIC_CUES[other].search(text)
        pause = "" if off_topic else _match(PAUSE_WORDS, text)
        when = _match(TIME_WORDS, text) or _match(RETURN_TIME, text)
        labels, hits = PAUSE_LABELS, [names, pause, when]
        if blame:
            message = f"「{blame}」在评价对方。试着用“我”开头，说清想暂停哪件事。"
        elif not pause:
            message = f"还没听到暂停的请求。可以直接说“我想先不聊{topic}”。"
        elif not names:
            message = f"「{pause}」表达了暂停。加上“{topic}”，让家人知道你想停下哪个话题。"
        elif not when:
            message = f"「{pause}」说清了边界。可以补一句你想什么时候再谈。"
        elif RETURN_TIME.search(text):
            message = f"「{pause}」说清了请求，也约好了再谈的时间。可以先听听对方怎么回应。"
        else:
            message = f"「{pause}」和「{when}」说清了这次的边界。愿意的话，再约一个具体时间。"
        subject = "考研" if scene == "exam" else "找工作的进度"
        rewrite = f"我今晚先不聊{subject}，等我想好了再说。"
        if pause and names and when and not blame:
            rewrite = text if RETURN_TIME.search(text) else f"我今晚先不聊{subject}。周日晚上我们再聊，好吗？"
        boundary = bool(pause)
    else:
        labels = PLAN_LABELS
        choice = _match(CHOICE[scene], text)
        reason = _match(REASON, text)
        step = _match(STEPS[scene], text)
        hits = [choice, reason, step]
        if blame:
            message = f"「{blame}」把重点放在对方身上。先说你的选择，再解释理由。"
        elif not choice:
            message = "先把选择说出来，让家人听清你更想走哪条路。"
        elif not reason:
            message = f"「{choice}」点明了方向。你最看重这条路的哪一点？"
        elif not step:
            message = "选择和理由都有了。接下来准备做哪件小事，什么时候做？"
        elif not RETURN_TIME.search(text):
            message = f"「{step}」让计划更具体了。再约个时间和家人聊进展吧。"
        else:
            message = f"从「{choice}」说到「{step}」，理由和下一步都有了。可以接着练家人对备选方案的追问。"
        rewrite = ("我想先就业，因为想积累项目经验。这周我会改简历，周日再聊进展。"
                   if scene == "career" else "我想读研，因为想深入学这个方向。这周我会查招生简章，周日再一起看。")
        if all(hits) and not blame:
            rewrite = text
        boundary = False
    # A follow-up can supply just the missing detail. Retrying the same question
    # uses its original context, so a discarded attempt cannot inflate the result.
    previous = [i for i in range(3) if not hits[i] and req.known[i]]
    if previous and not blame:
        for i in previous:
            hits[i] = "前文"
        added = [labels[i] for i in range(3) if i not in previous and hits[i]]
        missing = [labels[i] for i in range(3) if not hits[i]]
        message = ("这一句补充了" + "和".join(added) + "。" if added else "前面的回答已经交代了一部分。")
        if missing:
            message += f"还可以说说你的{missing[0]}。"
        elif added:
            message += "和上一问连起来，意思就完整了。"
        else:
            message = "前面已经说清了目标。这一次只要回应家人刚才的疑问就好。"
        if not missing:
            rewrite = text
    marks = [{"label": label, "hit": bool(hit), "phrase": hit} for label, hit in zip(labels, hits)]
    marks.append({"label": labels[-1], "hit": not blame, "phrase": blame})
    return {"marks": marks, "message": message, "rewrite": rewrite, "boundary": boundary,
            "steps": state["steps"] + ["observe"]}


def evidence(state, retriever):
    req = state["req"]
    text = req.text
    if not state["marks"][-1]["hit"]:
        query = "亲子冲突怎么沟通 你总是 怎么开口 表达感受 提要求"
        refs = ("KB-CNF-001", "KB-CNF-002")
    elif req.goal == "plan":
        query = "怎么沟通 你目前更倾向哪一个 原因是什么 指导 提问 你该考研"
        refs = ("KB-BND-032", "KB-CNF-001")
    elif state["marks"][1]["hit"]:
        query = "边界 怎么说 约定专属沟通时间 什么时候聊 每周聊一次"
        refs = ("KB-BND-023",)
    else:
        query = f"{TOPICS[req.scene]} 边界表达 暂时不谈 先别问 沟通时机 约定时间"
        refs = ("KB-BND-023", "KB-BND-025")
    support = SupportState(wants=["draft"], evidence=[text])
    view = retriever.run(TurnRequest(message=query), support, [])
    eligible = [
        entry for entry in view.used
        if entry.id in refs and entry.authorization == "public_citation"
        and entry.review_status in {"source_verified", "expert_reviewed"}
        and "draft" in entry.use_for
        and not any(trigger and trigger in text for trigger in entry.not_applicable_when)
    ][:1]
    view = replace(view, used=eligible)
    decision = PolicyDecisionV2(selected="draft", allowed=["draft"])
    ref = view.used_ids[0] if view.used else ""
    check = check_citations(ref, view, support, decision, text)
    coach = {"text": state["message"], "rewrite": state["rewrite"], "marks": state["marks"],
             "sources": [card.model_dump() for card in source_cards(view)] if check.ok else [],
             "citation": check.model_dump() if ref else None}
    return {"coach": coach, "steps": state["steps"] + ["retrieve", "verify"]}


def followups(state):
    req = state["req"]
    topic = TOPICS[req.scene]
    first, second, third, tone = [item["hit"] for item in state["marks"]]
    options = []
    if not tone:
        options.extend(["刚刚是不是问得太急了？你希望我怎么问？", "我有点着急了。你最希望我听懂哪一点？"])
    if req.goal == "pause":
        if not second:
            options.append(f"你想先聊一聊{topic}，还是等准备好了再说？")
        elif RETURN_TIME.search(req.text):
            options.append(f"那就按你说的时间。到时候你想先聊{topic}的哪一部分？")
        elif req.branch != "accept":
            options.append(f"那咱们什么时候再聊{topic}？")
        if second:
            options.extend([f"我听到你想先停一下。下次聊{topic}时，想让我怎么帮你？",
                            "好，那今天先到这儿。下次你来找我聊，行吗？"])
        else:
            options.append("好，那我先听。你最希望我理解的是什么？")
    else:
        if not first:
            options.append("你心里更倾向哪条路呢？")
        elif not second:
            options.append(f"你说想{topic}，最吸引你的是什么？")
        if not third:
            options.append("你准备先做什么？怎么知道这条路合不合适？")
        else:
            options.append("要是第一批简历都没回音，你打算怎么办？" if req.scene == "career"
                           else "要是模拟成绩没到目标，你准备怎么调整？")
        if third and req.branch != "accept":
            options.append("要是到时候不太顺利，你会考虑别的选择吗？")
        options.append("我听到了，你希望家里怎么支持你？")
    if req.branch == "accept":
        options.insert(0, "好，就照你的节奏来。下次等你主动告诉我进展，好吗？")
    seen = {req.question, *req.asked}
    options = [p for p in options if p not in seen][:4]
    # The current question plus the eight retained prompts can exclude nine
    # options. Always leave at least two distinct, unseen choices.
    for p in ("好，那接下来你希望我怎么配合？", "好，你还有什么希望我了解的吗？",
              "这件事我们先说到这里，行吗？", "我先听你说，还有哪一点我没听明白？",
              "下次我们单独聊，还是一起聊会更舒服？", "以后我着急的时候，你希望怎么提醒我？",
              "家里人要是问起，我怎么回答比较好？", "这件事你希望自己做决定的部分有哪些？",
              "你希望我给点建议，还是先听你说完？", "你愿意让我把刚才听懂的说一遍吗？",
              "那你希望我们接下来先做些什么？"):
        if len(options) >= 2:
            break
        if p not in seen and p not in options:
            options.append(p)
    return {"candidates": options, "selected": 0, "steps": state["steps"] + ["options"]}


def build_graph(get_retriever, choose):
    graph = StateGraph(GraphState)
    graph.add_node("screen", gate)
    graph.add_node("parent", opening)
    graph.add_node("observe", observe)
    graph.add_node("sources", lambda state: evidence(state, get_retriever()))
    graph.add_node("options", followups)
    graph.add_node("select", choose)
    graph.add_edge(START, "screen")
    graph.add_conditional_edges("screen", lambda state: state["route"], {
        "open": "parent", "coach": "observe", "clarify": END, "handoff": END,
    })
    graph.add_edge("parent", END)
    graph.add_edge("observe", "sources")
    graph.add_edge("sources", "options")
    graph.add_edge("options", "select")
    graph.add_edge("select", END)
    return graph.compile()
