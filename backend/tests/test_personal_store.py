"""Concurrency and account lifecycle checks for the shared SQLite store."""
import asyncio

from fastapi import HTTPException
import pytest

from app.ccare.personal import FeedbackSubmit, MemoryUpdate, PersonalStore


async def account(store, name):
    uid = await store.register(name, "synthetic-password")
    return uid, await store.issue(uid)


@pytest.mark.asyncio
async def test_receipts_validate_object_account_and_session_and_count_once(tmp_path):
    store = PersonalStore(tmp_path / "auth.db", 3600)
    await store.initialize()
    alice, bob = await account(store, "alice"), await account(store, "bob")
    offer = store.offer_feedback(alice, "exam", draft_style="detailed")
    target = next(target for target in offer["targets"] if target["kind"] == "draft")
    submit = FeedbackSubmit(turn_id=offer["turn_id"], target_id=target["id"], signal="too_long")
    with pytest.raises(HTTPException) as exc:
        await store.record_feedback(bob, submit)
    assert exc.value.status_code == 404
    with pytest.raises(HTTPException) as exc:
        await store.record_feedback(alice, submit.model_copy(update={"signal": "irrelevant"}))
    assert exc.value.status_code == 422

    responses = await asyncio.gather(*(store.record_feedback(alice, submit) for _ in range(3)))
    assert sorted(response["duplicate"] for response in responses) == [False, True, True]
    proposals = [response["memory_proposal"] for response in responses]
    assert len({proposal["id"] for proposal in proposals}) == 1
    assert proposals[0]["status"] == "pending"
    data = await store.export_personal(alice[0])
    assert len(data["feedback"]) == len(data["memories"]) == 1
    assert (await store.context(alice[0], "exam")).draft_signals["detailed"].count == 1
    assert not (await store.context(alice[0], "career")).draft_signals
    assert not (await store.context(bob[0], "exam")).draft_signals

    new_session = alice[0], await store.issue(alice[0])
    for session in (alice, new_session):
        with pytest.raises(HTTPException) as exc:
            await store.record_feedback(session, submit)
        assert exc.value.status_code == 404
    with pytest.raises(HTTPException) as exc:
        await store.propose(alice, "exam", "support", "listen", "手动添加")
    assert exc.value.status_code == 401

    await store.erase(alice[0])
    assert await store.export_personal(alice[0]) == {"memories": [], "feedback": []}
    assert await store.resolve(new_session[1]) is None
    assert await store.resolve(bob[1]) == bob[0]


@pytest.mark.asyncio
async def test_memory_revision_conflict_and_scoped_fallback(tmp_path):
    path = tmp_path / "auth.db"
    store = PersonalStore(path, 3600)
    await store.initialize()
    alice = await account(store, "alice")
    fallback = await store.propose(alice, "general", "support", "listen", "手动添加")
    exam = await store.propose(alice, "exam", "support", "clarify", "手动添加")
    for memory in (fallback, exam):
        await store.update_memory(alice, memory["id"], MemoryUpdate(action="confirm"))

    # A new process reads the existing account and scoped preference.
    restarted = PersonalStore(path, 3600)
    await restarted.initialize()
    login = alice[0], await restarted.issue(alice[0])
    exam_loaded = (await restarted.context(login[0], "exam")).memories["support"]
    assert exam_loaded["value"] == "clarify"
    assert (await restarted.context(login[0], "career")).memories["support"]["value"] == "listen"
    updated = await restarted.update_memory(
        login, exam["id"], MemoryUpdate(action="correct", value="listen", updated_at=exam_loaded["updated_at"]),
    )
    assert updated["status"] == "pending"
    assert (await restarted.context(login[0], "exam")).memories["support"]["id"] == fallback["id"]
    with pytest.raises(HTTPException) as exc:
        await restarted.update_memory(
            login, exam["id"], MemoryUpdate(action="confirm", updated_at=exam_loaded["updated_at"]),
        )
    assert exc.value.status_code == 409
    await restarted.delete_memory(login, exam["id"])
    assert {memory["id"] for memory in await restarted.list_memories(login[0])} == {fallback["id"]}
