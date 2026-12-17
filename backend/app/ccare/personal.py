"""Account-scoped memory and feedback for the C-CARE website."""
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import secrets
import time
from typing import Literal

import aiosqlite
from fastapi import Depends, HTTPException
from pydantic import Field, model_validator

from .auth import AuthStore, active_user, token_hash
from .schemas import StrictModel

Scene = Literal["general", "exam", "career"]
MemoryKind = Literal["support", "draft_style", "expression", "fact"]
Signal = Literal["irrelevant", "too_long", "useful", "misunderstood", "prefer_listen"]
SCENE_NAMES = {"general": "一般情境", "exam": "家里聊考研", "career": "家里聊就业"}
CHOICES = {"support": {"listen", "clarify"}, "draft_style": {"short", "detailed"}}
MEMORY_FIELDS = "id, scene, kind, value, evidence, status, updated_at"
SIGNALS = {
    "source": ("irrelevant",),
    "draft": ("too_long", "useful"),
    "understanding": ("misunderstood",),
    "support": ("prefer_listen",),
}
MAX_FEEDBACK_OFFERS = 1024


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _validate_value(kind: str, value: str) -> str:
    value = value.strip()
    if not value or len(value) > 500 or (kind in CHOICES and value not in CHOICES[kind]):
        raise HTTPException(422, "请输入这个记忆类别支持的内容")
    return value


class MemoryCreate(StrictModel):
    scene: Scene
    kind: MemoryKind
    value: str = Field(min_length=1, max_length=500)


class MemoryUpdate(StrictModel):
    action: Literal["confirm", "correct", "revoke"]
    value: str | None = Field(default=None, min_length=1, max_length=500)
    updated_at: str | None = Field(default=None, max_length=40)

    @model_validator(mode="after")
    def value_for_correction(self):
        if (self.action == "correct") != (self.value is not None):
            raise ValueError("A corrected value is required for correction only")
        return self


class FeedbackSubmit(StrictModel):
    turn_id: str = Field(min_length=16, max_length=48)
    target_id: str = Field(min_length=16, max_length=48)
    signal: Signal


@dataclass(frozen=True)
class FeedbackScore:
    count: int
    score: float


@dataclass
class PersonalContext:
    memories: dict[str, dict]
    source_signals: dict[str, FeedbackScore]
    draft_signals: dict[str, FeedbackScore]


@dataclass(frozen=True)
class FeedbackOffer:
    account_id: str
    session_digest: str
    scene: Scene
    expires_at: float
    targets: dict[str, tuple[str, str]]


class PersonalStore(AuthStore):
    def __init__(self, path, ttl):
        super().__init__(path, ttl)
        self._feedback_offers: OrderedDict[str, FeedbackOffer] = OrderedDict()

    async def initialize(self):
        await super().initialize()
        async with aiosqlite.connect(self.path) as db:
            await db.executescript("""
                CREATE TABLE IF NOT EXISTS personal_memories (
                    id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    scene TEXT NOT NULL CHECK(scene IN ('general', 'exam', 'career')),
                    kind TEXT NOT NULL CHECK(kind IN ('support', 'draft_style', 'expression', 'fact')),
                    value TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending', 'confirmed', 'revoked')),
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS personal_memory_lookup
                    ON personal_memories(account_id, status, scene, kind, updated_at);
                CREATE UNIQUE INDEX IF NOT EXISTS personal_confirmed_preference
                    ON personal_memories(account_id, scene, kind)
                    WHERE status='confirmed' AND kind IN ('support', 'draft_style');
                CREATE TABLE IF NOT EXISTS personal_feedback (
                    account_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    turn_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    scene TEXT NOT NULL CHECK(scene IN ('general', 'exam', 'career')),
                    kind TEXT NOT NULL CHECK(kind IN ('source', 'draft', 'understanding', 'support')),
                    object_id TEXT NOT NULL,
                    signal TEXT NOT NULL CHECK(signal IN
                        ('irrelevant', 'too_long', 'useful', 'misunderstood', 'prefer_listen')),
                    updated_at TEXT NOT NULL,
                    proposal_id TEXT REFERENCES personal_memories(id) ON DELETE SET NULL,
                    PRIMARY KEY (account_id, turn_id, kind, object_id)
                );
                CREATE INDEX IF NOT EXISTS personal_feedback_ranking
                    ON personal_feedback(account_id, scene, kind, object_id);
            """)

    @asynccontextmanager
    async def _connection(self):
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("PRAGMA foreign_keys=ON")
            yield db

    @asynccontextmanager
    async def _write(self, auth):
        uid, token = auth
        async with self._connection() as db:
            await db.execute("PRAGMA secure_delete=ON")
            # Revalidate under the same write lock used by logout and account deletion.
            await db.execute("BEGIN IMMEDIATE")
            if await active_user(db, token) != uid:
                raise HTTPException(401, "登录已失效")
            yield db
            await db.commit()

    @staticmethod
    async def _memory(db, uid, memory_id):
        async with db.execute(
            f"SELECT {MEMORY_FIELDS} FROM personal_memories WHERE account_id=? AND id=?",
            (uid, memory_id),
        ) as cursor:
            row = await cursor.fetchone()
        return dict(row) if row else None

    async def _propose(self, db, uid, scene, kind, value, evidence, *, from_feedback=False):
        value = _validate_value(kind, value)
        async with db.execute(
            f"""SELECT {MEMORY_FIELDS} FROM personal_memories
                WHERE account_id=? AND scene=? AND kind=? AND value=?
                ORDER BY CASE status WHEN 'confirmed' THEN 0 WHEN 'pending' THEN 1 ELSE 2 END,
                         updated_at DESC LIMIT 1""",
            (uid, scene, kind, value),
        ) as cursor:
            previous = await cursor.fetchone()
        if previous:
            if previous["status"] != "revoked":
                return dict(previous)
            if from_feedback:
                # An automatic suggestion should not resurface a withdrawn preference.
                return None
        memory = {
            "id": secrets.token_urlsafe(18), "scene": scene, "kind": kind,
            "value": value, "evidence": evidence, "status": "pending", "updated_at": _timestamp(),
        }
        await db.execute(
            f"""INSERT INTO personal_memories(account_id, {MEMORY_FIELDS})
                VALUES (:account_id, :id, :scene, :kind, :value, :evidence, :status, :updated_at)""",
            {**memory, "account_id": uid},
        )
        return memory

    async def propose(self, auth, scene: Scene, kind: MemoryKind, value: str, evidence: str) -> dict:
        async with self._write(auth) as db:
            return await self._propose(db, auth[0], scene, kind, value, evidence[:500])

    async def list_memories(self, uid):
        async with self._connection() as db:
            rows = await db.execute_fetchall(
                f"""SELECT {MEMORY_FIELDS} FROM personal_memories
                    WHERE account_id=? ORDER BY updated_at DESC, id""", (uid,),
            )
        return [dict(row) for row in rows]

    async def update_memory(self, auth, memory_id, update: MemoryUpdate):
        uid = auth[0]
        async with self._write(auth) as db:
            memory = await self._memory(db, uid, memory_id)
            if memory is None:
                raise HTTPException(404, "没有找到这条记忆")
            if update.updated_at is not None and update.updated_at != memory["updated_at"]:
                raise HTTPException(409, "这条记忆已更新，请重新打开后操作")
            now = _timestamp()
            if update.action == "confirm":
                if memory["status"] == "confirmed":
                    return memory
                if memory["status"] != "pending":
                    raise HTTPException(409, "请先更正这条已撤回的记忆")
                if memory["kind"] in CHOICES:
                    await db.execute(
                        """UPDATE personal_memories SET status='revoked', updated_at=?
                           WHERE account_id=? AND scene=? AND kind=? AND status='confirmed'""",
                        (now, uid, memory["scene"], memory["kind"]),
                    )
                memory["status"] = "confirmed"
            elif update.action == "revoke":
                if memory["status"] == "revoked":
                    return memory
                memory["status"] = "revoked"
            else:
                memory.update(
                    value=_validate_value(memory["kind"], update.value),
                    evidence="你在个人记忆中更正了这条内容。",
                    status="pending",
                )
            memory["updated_at"] = now
            await db.execute(
                """UPDATE personal_memories SET value=:value, evidence=:evidence,
                          status=:status, updated_at=:updated_at
                   WHERE account_id=:account_id AND id=:id""",
                {**memory, "account_id": uid},
            )
            return memory

    async def delete_memory(self, auth, memory_id):
        async with self._write(auth) as db:
            cursor = await db.execute(
                "DELETE FROM personal_memories WHERE account_id=? AND id=?", (auth[0], memory_id),
            )
            if cursor.rowcount != 1:
                raise HTTPException(404, "没有找到这条记忆")

    async def export_personal(self, uid):
        async with self._connection() as db:
            await db.execute("BEGIN")
            memories = await db.execute_fetchall(
                f"""SELECT {MEMORY_FIELDS} FROM personal_memories
                    WHERE account_id=? ORDER BY updated_at DESC, id""", (uid,),
            )
            feedback = await db.execute_fetchall(
                """SELECT turn_id, target_id, scene, kind, object_id, signal, updated_at, proposal_id
                   FROM personal_feedback WHERE account_id=? ORDER BY updated_at DESC, target_id""",
                (uid,),
            )
        return {"memories": [dict(row) for row in memories], "feedback": [dict(row) for row in feedback]}

    async def context(self, uid, scene: Scene | None) -> PersonalContext:
        scene = scene or "general"
        async with self._connection() as db:
            await db.execute("BEGIN")
            rows = await db.execute_fetchall(
                f"""SELECT {MEMORY_FIELDS} FROM personal_memories
                    WHERE account_id=? AND status='confirmed' AND scene IN (?, 'general')
                    ORDER BY (scene=?) DESC, updated_at DESC, id""", (uid, scene, scene),
            )
            counts = await db.execute_fetchall(
                """SELECT kind, object_id, COUNT(*) AS samples,
                          AVG(CASE signal WHEN 'useful' THEN 1 ELSE -1 END) AS score
                   FROM personal_feedback WHERE account_id=? AND scene=? AND kind IN ('source', 'draft')
                   GROUP BY kind, object_id""", (uid, scene),
            )
        memories = {}
        for row in rows:
            memories.setdefault(row["kind"], dict(row))
        scores = {"source": {}, "draft": {}}
        for row in counts:
            scores[row["kind"]][row["object_id"]] = FeedbackScore(row["samples"], row["score"])
        return PersonalContext(memories, scores["source"], scores["draft"])

    def offer_feedback(self, auth, scene: Scene, *, source_ids=(), draft_style=None,
                       understanding=True, preference=True):
        """Offer only actual displayed objects, using server-issued IDs."""
        now = time.monotonic()
        while self._feedback_offers:
            oldest = next(iter(self._feedback_offers.values()))
            if oldest.expires_at > now and len(self._feedback_offers) < MAX_FEEDBACK_OFFERS:
                break
            self._feedback_offers.popitem(last=False)
        targets = [("source", source_id) for source_id in dict.fromkeys(source_ids)]
        if draft_style in CHOICES["draft_style"]:
            targets.append(("draft", draft_style))
        if understanding:
            targets.append(("understanding", "reply"))
        if preference:
            targets.append(("support", "strategy"))
        turn_id = secrets.token_urlsafe(18)
        by_id = {secrets.token_urlsafe(18): target for target in targets}
        self._feedback_offers[turn_id] = FeedbackOffer(
            auth[0], token_hash(auth[1]), scene, now + min(self.ttl, 1800), by_id,
        )
        return {
            "turn_id": turn_id,
            "targets": [
                {"id": target_id, "kind": kind, "object_id": object_id, "signals": list(SIGNALS[kind])}
                for target_id, (kind, object_id) in by_id.items()
            ],
        }

    async def issue(self, uid: str) -> str:
        token = await super().issue(uid)
        self._forget_account_offers(uid)
        return token

    async def erase(self, uid: str):
        await super().erase(uid)
        self._forget_account_offers(uid)

    def _forget_account_offers(self, uid):
        turns = [turn for turn, offer in self._feedback_offers.items() if offer.account_id == uid]
        for turn in turns:
            del self._feedback_offers[turn]

    def forget_feedback(self, token):
        digest = token_hash(token)
        turns = [turn for turn, offer in self._feedback_offers.items() if offer.session_digest == digest]
        for turn in turns:
            del self._feedback_offers[turn]

    async def record_feedback(self, auth, feedback: FeedbackSubmit):
        uid, token = auth
        offer = self._feedback_offers.get(feedback.turn_id)
        if (offer is None or offer.expires_at <= time.monotonic()
                or offer.account_id != uid or offer.session_digest != token_hash(token)
                or feedback.target_id not in offer.targets):
            raise HTTPException(404, "这项反馈不属于当前对话，或已过期")
        kind, object_id = offer.targets[feedback.target_id]
        if feedback.signal not in SIGNALS[kind]:
            raise HTTPException(422, "这项反馈不适用于该对象")
        key = (uid, feedback.turn_id, kind, object_id)
        async with self._write(auth) as db:
            async with db.execute(
                """SELECT signal, proposal_id FROM personal_feedback
                   WHERE account_id=? AND turn_id=? AND kind=? AND object_id=?""", key,
            ) as cursor:
                previous = await cursor.fetchone()
            if previous:
                signal = previous["signal"]
                proposal = await self._memory(db, uid, previous["proposal_id"]) if previous["proposal_id"] else None
            else:
                signal = feedback.signal
                proposal = await self._reflect(db, uid, offer.scene, object_id, signal)
                await db.execute(
                    """INSERT INTO personal_feedback
                       (account_id, turn_id, kind, object_id, target_id, scene, signal, updated_at, proposal_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (*key, feedback.target_id, offer.scene, signal, _timestamp(), proposal["id"] if proposal else None),
                )
        return {
            "duplicate": previous is not None,
            "signal": signal,
            "memory_proposal": proposal if proposal and proposal["status"] == "pending" else None,
            "action": "correct" if signal == "misunderstood" else None,
        }

    async def _reflect(self, db, uid, scene, object_id, signal):
        if signal == "prefer_listen":
            kind, value, evidence = "support", "listen", "你对本轮回应选择了「这类对话先倾听」。"
        elif signal == "too_long" and object_id == "detailed":
            kind, value, evidence = "draft_style", "short", "你把本轮较详细的沟通草稿标记为「太长」。"
        else:
            return None
        return await self._propose(db, uid, scene, kind, value, evidence, from_feedback=True)


def install_personal(app, identity, store: PersonalStore, limiter):
    def limit(auth):
        limiter.check(("personal", auth[0]), 40, 60)

    @app.get("/personal/memories")
    async def list_memories(auth=Depends(identity)):
        return {"memories": await store.list_memories(auth[0])}

    @app.post("/personal/memories")
    async def create_memory(req: MemoryCreate, auth=Depends(identity)):
        limit(auth)
        return await store.propose(auth, req.scene, req.kind, req.value, "你在个人记忆中填写了这条内容。")

    @app.patch("/personal/memories/{memory_id}")
    async def update_memory(memory_id: str, req: MemoryUpdate, auth=Depends(identity)):
        limit(auth)
        return await store.update_memory(auth, memory_id, req)

    @app.delete("/personal/memories/{memory_id}")
    async def delete_memory(memory_id: str, auth=Depends(identity)):
        limit(auth)
        await store.delete_memory(auth, memory_id)
        return {"ok": True}

    @app.post("/personal/feedback")
    async def submit_feedback(req: FeedbackSubmit, auth=Depends(identity)):
        limit(auth)
        return await store.record_feedback(auth, req)
