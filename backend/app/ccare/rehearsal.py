"""Per-login rehearsal state. Only explicitly chosen memories enter SQLite."""
from collections import OrderedDict
from dataclasses import dataclass, field, replace

from time import monotonic
from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import Field

from .agent_runtime import AgentClient
from .auth import token_hash
from .engine import SAFETY
from .sansi import BRANCHES, GOALS, PLAN_GOALS, Goal, Scene, Branch, PracticeInput, screen
from .schemas import StrictModel


class RehearsalAction(StrictModel):
    action: Literal[
        "start", "reply", "continue", "retry", "switch", "pause", "resume", "end", "keep",
        "simulated", "real", "listen", "reset",
    ]
    version: int = Field(ge=0, strict=True)
    goal: Goal = "pause"
    scene: Scene | None = None
    branch: Branch | None = None
    text: str | None = Field(default=None, min_length=1, max_length=500)
    readiness: int | None = Field(default=None, ge=1, le=5, strict=True)
    keep: Literal["expression", "short", "detailed", "listen"] | None = None
    eligible: bool = False  # Accepted for older demo clients.


@dataclass
class Rehearsal:
    state: str = "choose"
    version: int = 0
    scene: Scene | None = None
    branch: Branch | None = None
    lines: list[dict] = field(default_factory=list)
    coach: dict | None = None
    boundary_expressed: bool | None = None
    safety_reply: str | None = None
    memory_proposal: dict | None = None
    readiness_before: int | None = None
    readiness_after: int | None = None
    paused_from: str | None = None
    touched: float = field(default_factory=monotonic)
    goal: Goal = "pause"
    rounds: list[dict] = field(default_factory=list)
    completed: int = 0
    question_no: int = 1
    known: tuple[bool, bool, bool] = (False, False, False)
    asked: list[str] = field(default_factory=list)
    next_line: str | None = None
    trace: dict | None = None
    owner: str = field(default="", repr=False)

    @property
    def can_keep(self):
        return self.state == "ended" and self.coach is not None and self.memory_proposal is None

    @property
    def label(self):
        return (PLAN_GOALS if self.goal == "plan" else GOALS).get(self.scene)

    def attempt(self, branch, partner):
        self.branch, self.state = branch, "practice"
        self.lines = [line("partner", partner)]
        self.coach = self.boundary_expressed = None

    def view(self):
        return {
            "goal": self.goal, "label": self.label,
            "rounds": self.rounds, "completed": self.completed, "trace": self.trace,
            "question_no": self.question_no, "next_line": self.next_line,
            "plan_goals": [{"id": key, "label": value} for key, value in PLAN_GOALS.items()],
            "state": self.state, "version": self.version, "scene": self.scene,
            "branch": self.branch, "lines": self.lines, "coach": self.coach,
            "boundary_expressed": self.boundary_expressed, "safety_reply": self.safety_reply,
            "can_keep": self.can_keep, "memory_proposal": self.memory_proposal,
            "readiness_before": self.readiness_before, "readiness_after": self.readiness_after,
            "goals": [{"id": key, "label": value} for key, value in GOALS.items()],
            "branches": [{"id": key, "label": value} for key, value in BRANCHES.items()],
        }


def line(role, text):
    return {"role": role, "text": text, "simulated": True}


def install_rehearsal(app, identity, store, get_retriever, limiter):
    agent = AgentClient(get_retriever)
    app.state.sansi = agent
    pending = set()
    sessions = OrderedDict()
    ttl = 60 * 60
    max_sessions = 512

    def forget_session(token, uid=None):
        if uid is not None:
            sessions.pop(uid, None)
            return
        digest = token_hash(token)
        for key, session in sessions.items():
            if session.owner == digest:
                del sessions[key]
                return

    def load_session(key, owner):
        now = monotonic()
        while sessions and next(iter(sessions.values())).touched < now - ttl:
            sessions.popitem(last=False)
        session = sessions.get(key)
        if session is not None and session.owner == owner:
            return session
        sessions.pop(key, None)
        return Rehearsal()

    @app.get("/rehearsal")
    async def get_rehearsal(auth=Depends(identity)):
        session = load_session(auth[0], token_hash(auth[1]))
        if session.memory_proposal:
            items = await store.list_memories(auth[0])
            session.memory_proposal = next((m for m in items if m["id"] == session.memory_proposal["id"]), None)
        return session.view()

    @app.post("/rehearsal")
    async def update_rehearsal(req: RehearsalAction, auth=Depends(identity)):
        key, owner = auth[0], token_hash(auth[1])
        limiter.check(("rehearsal", key), 30, 60)
        session = load_session(key, owner)
        if req.version != session.version or key in pending:
            raise HTTPException(409, "演练状态已更新，请重新读取后继续")
        pending.add(key)
        try:
            # Work on a copy. Failed calls leave the previous question and version intact.
            candidate = await advance(replace(session), req, auth)
            if await store.resolve(auth[1]) != key:
                raise HTTPException(401, "演练会话已结束")
            candidate.version += 1
            candidate.owner = owner
            candidate.touched = monotonic()
            sessions[key] = candidate
            sessions.move_to_end(key)
            if len(sessions) > max_sessions:
                sessions.popitem(last=False)
            return candidate.view()
        finally:
            pending.discard(key)

    async def advance(session, req, auth):
        action, phase = req.action, session.state
        if action == "reset":
            session = Rehearsal(version=session.version)
        elif action == "start" and phase in ("choose", "ended", "handoff"):
            if not req.scene or not req.branch:
                raise HTTPException(422, "请选择目标和对方的反应")
            session = Rehearsal(version=session.version, scene=req.scene, goal=req.goal,
                                readiness_before=req.readiness)
            result = await agent.invoke(PracticeInput(action="open", scene=req.scene, branch=req.branch,
                                                      goal=req.goal))
            session.attempt(req.branch, result["partner"])
            session.trace = result["trace"]
        elif action == "reply" and phase == "practice" and req.text:
            route, risk = screen(req.text)
            if route == "handoff":
                session = Rehearsal(state="handoff", version=session.version, safety_reply=SAFETY if risk else None)
            elif route == "clarify":
                session.state = "clarify"
            else:
                question = session.lines[0]["text"]
                result = await agent.invoke(PracticeInput(action="coach", scene=session.scene,
                    branch=session.branch, goal=session.goal, text=req.text, question=question,
                    known=session.known, asked=session.asked))
                session.coach, session.boundary_expressed = result["coach"], result["boundary"]
                session.trace, session.next_line = result["trace"], result["next_line"]
                session.lines = [*session.lines, line("user", req.text)]
                session.completed += 1
                session.rounds = session.rounds[-7:] + [{
                    "number": session.completed, "question_no": session.question_no, "branch": session.branch,
                    "question": question, "text": req.text, "feedback": session.coach["text"],
                    "marks": session.coach["marks"], "trace": session.trace,
                    "sources": [s["id"] for s in session.coach["sources"]],
                }]
                session.state = "feedback"
        elif action == "continue" and phase == "feedback" and session.next_line:
            session.question_no += 1
            session.known = tuple(m["hit"] for m in session.coach["marks"][:3])
            session.asked = [*session.asked[-7:], session.lines[0]["text"]]
            session.attempt(session.branch, session.next_line)
            session.next_line = None
        elif action in ("retry", "switch") and phase in ("practice", "feedback"):
            if action == "switch":
                if not req.branch:
                    raise HTTPException(422, "请选择新的反应")
                result = await agent.invoke(PracticeInput(action="open", scene=session.scene,
                    branch=req.branch, goal=session.goal))
                session.question_no += 1
                session.trace = result["trace"]
                session.known = (False, False, False)
                session.asked = []
                session.attempt(req.branch, result["partner"])
            else:
                session.attempt(session.branch, session.lines[0]["text"])
            session.next_line = None
        elif action == "pause" and phase in ("practice", "feedback", "clarify"):
            session.state, session.paused_from = "paused", phase
        elif action == "resume" and phase == "paused":
            session.state, session.paused_from = session.paused_from, None
        elif action == "end" and phase in ("practice", "feedback", "clarify", "paused"):
            session.state, session.readiness_after = "ended", req.readiness
        elif action == "simulated" and phase == "clarify":
            session.state = "practice"
        elif action == "real" and phase == "clarify":
            session = Rehearsal(state="handoff", version=session.version, safety_reply=SAFETY)
        elif action == "listen":
            session = Rehearsal(state="handoff", version=session.version, safety_reply=session.safety_reply)
        elif action == "keep" and session.can_keep and req.keep:
            kind, value, choice = {
                "expression": ("expression", session.lines[-1]["text"], "保留自己说的原句（模拟台词）"),
                "short": ("draft_style", "short", "希望用短句表达"),
                "detailed": ("draft_style", "detailed", "希望把表达写得详细一些"),
                "listen": ("support", "listen", "遇到类似情况时先倾听"),
            }[req.keep]
            session.memory_proposal = await store.propose(
                auth, session.scene, kind, value, f"三思「{session.label}」结束时主动选择{choice}",
            )
        else:
            raise HTTPException(409, "当前状态无法执行此操作")
        return session

    return forget_session
