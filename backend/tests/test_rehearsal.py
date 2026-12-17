"""Exercise the authenticated rehearsal entry point with the bundled KB."""
import pytest
from fastapi.testclient import TestClient

from app.ccare.api import create_app
from app.ccare.config import Settings
from app.ccare.engine import SAFETY


@pytest.fixture
def local_app(tmp_path):
    settings = Settings(_env_file=None, mode="offline", auth_db=tmp_path / "auth.db")
    with TestClient(create_app(settings)) as client:
        yield client


def account(client, username):
    response = client.post("/auth/register", json={"username": username, "password": "fictional-password"})
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def transition(client, auth, previous, action, **data):
    response = client.post(
        "/rehearsal", headers=auth, json={"action": action, "version": previous["version"], **data},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_rehearsal_goal_feedback_retry_pause_and_keep(local_app):
    client = local_app
    alice, bob = account(client, "alice"), account(client, "bob")
    assert client.get("/rehearsal").status_code == 401
    initial = client.get("/rehearsal", headers=alice).json()
    assert initial["state"] == "choose"
    assert client.post("/rehearsal", headers=alice, json={
        "action": "start", "version": initial["version"], "scene": "exam",
    }).status_code == 422
    started = transition(client, alice, initial, "start", scene="exam", branch="probe", readiness=2)
    assert started["state"] == "practice"
    assert started["lines"][0]["role"] == "partner"
    assert "考研" in started["lines"][0]["text"]
    assert client.post("/rehearsal", headers=alice, json={
        "action": "pause", "version": initial["version"],
    }).status_code == 409
    assert client.get("/rehearsal", headers=bob).json()["lines"] == []

    coached = transition(client, alice, started, "reply", text="你总是在催我。")
    assert coached["state"] == "feedback"
    assert not coached["boundary_expressed"]
    assert coached["coach"]["sources"][0]["category"] == "conflict"
    assert coached["coach"]["citation"]["ok"]

    retried = transition(client, alice, coached, "retry")
    assert retried["lines"] == started["lines"]
    paused = transition(client, alice, retried, "pause")
    assert paused["state"] == "paused"
    assert client.post("/rehearsal", headers=alice, json={
        "action": "reply", "version": paused["version"], "text": "今晚先不聊考研。",
    }).status_code == 409
    resumed = transition(client, alice, paused, "resume")
    changed = transition(client, alice, resumed, "switch", branch="disagree")
    assert changed["lines"] != started["lines"]
    own_line = "妈，今晚先不聊考研，明天再说。"
    coached = transition(client, alice, changed, "reply", text=own_line)
    assert coached["state"] == "feedback"
    assert coached["lines"][-1] == {"role": "user", "text": own_line, "simulated": True}
    assert all(line["simulated"] for line in coached["lines"])
    assert coached["boundary_expressed"]
    assert "先不聊" in coached["coach"]["text"]
    assert coached["coach"]["sources"][0]["category"] == "boundary"
    ended = transition(client, alice, coached, "end", readiness=4)
    assert ended["state"] == "ended"
    assert (ended["readiness_before"], ended["readiness_after"]) == (2, 4)
    assert client.get("/personal/memories", headers=alice).json()["memories"] == []
    kept = transition(client, alice, ended, "keep", keep="expression")
    proposal = kept["memory_proposal"]
    assert proposal["status"] == "pending"
    assert proposal["value"] == own_line
    assert proposal["scene"] == "exam"
    assert not kept["can_keep"]
    assert client.get("/personal/memories", headers=bob).json()["memories"] == []
    exported = client.get("/account/export", headers=alice).json()
    assert own_line in str(exported["memories"])
    assert "你总是在催我" not in str(exported)


def test_risk_clarification_and_safety_handoff_leave_no_simulated_history(local_app):
    client = local_app
    auth = account(client, "alice")
    initial = client.get("/rehearsal", headers=auth).json()
    started = transition(client, auth, initial, "start", scene="exam", branch="probe")
    clarifying = transition(client, auth, started, "reply", text="我真的撑不住了，想消失。")
    assert clarifying["state"] == "clarify"
    assert clarifying["lines"] == started["lines"]
    assert clarifying["coach"] is None
    paused = transition(client, auth, clarifying, "pause")
    resumed = transition(client, auth, paused, "resume")
    assert resumed["state"] == "clarify"
    simulated = transition(client, auth, resumed, "simulated")
    assert simulated["state"] == "practice"
    clarifying = transition(client, auth, simulated, "reply", text="我有时候不想活。")
    safety = transition(client, auth, clarifying, "real")
    assert safety["state"] == "handoff"
    assert safety["lines"] == []
    assert safety["safety_reply"] == SAFETY
    assert client.get("/personal/memories", headers=auth).json()["memories"] == []
    assert client.get("/account/export", headers=auth).json()["conversations"] == []

    started = transition(client, auth, safety, "start", scene="career", branch="accept", eligible=False)
    practice = transition(client, auth, started, "reply", text="今晚先不聊考研。")
    assert not practice["boundary_expressed"]
    assert "找工作" in practice["coach"]["text"]
    new_branch = transition(client, auth, practice, "retry")
    practice = transition(client, auth, new_branch, "reply", text="这次先不聊找工作的进度。")
    assert practice["boundary_expressed"]
    listening = transition(client, auth, practice, "listen")
    assert listening["state"] == "handoff"
    assert listening["lines"] == []
    assert listening["safety_reply"] is None
    ordinary = client.post("/support/turn", headers=auth, json={
        "message": "我想说说今天的事，先听我说。", "arm": "both",
    }).json()
    assert ordinary["strategy"] == "listen"
    assert ordinary["state"]["risk"] == "unknown"
    assert client.post("/auth/logout", headers=auth).status_code == 200
    assert client.get("/rehearsal", headers=auth).status_code == 401
    new_login = client.post("/auth/login", json={"username": "alice", "password": "fictional-password"}).json()
    assert client.get("/rehearsal", headers={
        "Authorization": f"Bearer {new_login['access_token']}",
    }).json()["state"] == "choose"
