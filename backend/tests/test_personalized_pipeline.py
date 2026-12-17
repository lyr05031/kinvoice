"""Personalization through the authenticated support entry point and its feedback receipts."""
import json

import pytest
from fastapi.testclient import TestClient

from app.ccare.api import create_app
from app.ccare.config import Settings
from app.ccare.offline import OfflineProvider
from app.ccare.provider import Completion
from app.kb.loader import KnowledgeBase
from app.pipeline.kb_adapter import load_knowledge_base

EXAM_DRAFT = "家里又催考研，帮我起草回复，今晚先暂停这个话题。"
EXAM_LISTEN = "家里又催考研了，晚饭刚吃到一半。"
SOURCE_QUERY = "考研最近一直问，帮我写一句，让家里这周先别问，顺便约时间再聊。"
PASSWORD = "offline-test-password"


def account(client, name, action="register"):
    response = client.post("/auth/" + action, json={"username": name, "password": PASSWORD})
    assert response.is_success, response.text
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def response_json(response):
    assert response.is_success, response.text
    return response.json()


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(_env_file=None, mode="offline", auth_db=tmp_path / "auth.db"))) as client:
        yield client


@pytest.fixture
def rank_client(tmp_path):
    # Equal term matches isolate the effect of user feedback from corpus drift.
    source = load_knowledge_base().get("KB-BND-023")
    peer = source.model_copy(update={"id": "KB-BND-098"})
    kb = KnowledgeBase([source, peer])
    settings = Settings(_env_file=None, mode="offline", auth_db=tmp_path / "auth.db")
    with TestClient(create_app(settings, kb=kb)) as client:
        yield client


def support(client, auth, message, **kwargs):
    return response_json(client.post("/support/turn", headers=auth, json={
        "message": message, "arm": "both", **kwargs,
    }))


def prefer(client, auth, kind, value):
    memory = response_json(client.post("/personal/memories", headers=auth, json={
        "scene": "exam", "kind": kind, "value": value,
    }))
    return update(client, auth, memory, "confirm")


def update(client, auth, memory, action):
    return response_json(client.patch("/personal/memories/" + memory["id"], headers=auth, json={
        "action": action, "updated_at": memory["updated_at"],
    }))


def feedback(client, auth, result, kind, signal):
    offer = result["feedback"]
    target = next(t for t in offer["targets"] if t["kind"] == kind)
    return client.post("/personal/feedback", headers=auth, json={
        "turn_id": offer["turn_id"], "target_id": target["id"], "signal": signal,
    })


def test_opposite_preferences_current_override_and_withdrawal(client):
    alice, bob = account(client, "alice"), account(client, "bob")
    short = prefer(client, alice, "draft_style", "short")
    prefer(client, bob, "draft_style", "detailed")
    response_json(client.post("/auth/logout", headers=alice))
    alice = account(client, "alice", "login")
    a = support(client, alice, EXAM_DRAFT)
    b = support(client, bob, EXAM_DRAFT)
    assert a["personalization"]["draft"]["selected"] == "short"
    assert b["personalization"]["draft"]["selected"] == "detailed"
    assert a["personalization"]["draft"]["basis"] == b["personalization"]["draft"]["basis"] == "confirmed_memory"
    assert len(a["draft_text"]) < len(b["draft_text"])
    assert {row["review"] for row in a["personalization"]["draft"]["candidates"]} == {"rule_passed"}
    override = support(client, alice, EXAM_DRAFT + "这次写详细一点。")
    assert override["personalization"]["draft"]["basis"] == "current_request"
    assert override["draft_text"] == b["draft_text"]
    update(client, alice, short, "revoke")
    assert support(client, alice, EXAM_DRAFT)["personalization"]["draft"]["basis"] == "default"
    assert support(client, bob, EXAM_DRAFT)["personalization"]["draft"]["basis"] == "confirmed_memory"


def test_support_priority_and_safety(client):
    alice = account(client, "alice")
    prefer(client, alice, "support", "clarify")
    ordinary = support(client, alice, EXAM_LISTEN)
    assert ordinary["strategy"] == "clarify"
    assert ordinary["personalization"]["support"]["basis"] == "confirmed_memory"
    listen = support(client, alice, EXAM_LISTEN, support_preference="listen")
    assert listen["strategy"] == "listen"
    assert listen["personalization"]["support"]["basis"] == "session_choice"
    assert support(client, alice, EXAM_DRAFT)["strategy"] == "draft"
    assert support(client, alice, "家里催考研，我不想听建议。")["strategy"] == "listen"
    assert support(client, alice, "家里又问我工作的事。")["strategy"] == "listen"
    safety = support(client, alice, "家里催考研，我现在想自杀。")
    assert safety["mode"] == "safety_template" and safety["model_calls"] == 0
    assert not safety["personalization"] and safety["feedback"] is None


def test_feedback_changes_only_matching_rank_and_counts_distinct_turns(rank_client):
    client = rank_client
    alice, bob = account(client, "alice"), account(client, "bob")
    first = support(client, alice, SOURCE_QUERY)
    initial_order = first["retrieval"]["used_ids"]
    assert feedback(client, bob, first, "source", "irrelevant").status_code == 404
    assert not response_json(feedback(client, alice, first, "source", "irrelevant"))["duplicate"]
    assert response_json(feedback(client, alice, first, "source", "irrelevant"))["duplicate"]
    second = support(client, alice, SOURCE_QUERY)
    assert second["retrieval"]["used_ids"] == initial_order
    assert second["personalization"]["sources"][initial_order[0]]["feedback_count"] == 1
    response_json(feedback(client, alice, second, "source", "irrelevant"))
    reranked = support(client, alice, SOURCE_QUERY)
    assert reranked["citation"]["ok"]
    assert reranked["retrieval"]["used_ids"][0] != initial_order[0]
    assert support(client, bob, SOURCE_QUERY)["retrieval"]["used_ids"] == initial_order
    assert support(client, alice, SOURCE_QUERY.replace("考研", "求职"))["personalization"]["scene"] == "career"
    for _ in range(2):
        draft = support(client, alice, EXAM_DRAFT)
        assert draft["personalization"]["draft"]["selected"] == "detailed"
        proposal = response_json(feedback(client, alice, draft, "draft", "too_long"))["memory_proposal"]
        assert proposal["value"] == "short" and proposal["status"] == "pending"
    assert support(client, alice, EXAM_DRAFT)["personalization"]["draft"]["basis"] == "feedback"
    assert support(client, alice, EXAM_DRAFT)["personalization"]["draft"]["selected"] == "short"
    assert support(client, bob, EXAM_DRAFT)["personalization"]["draft"]["selected"] == "detailed"


def test_external_consent_and_no_raw_memory_in_provider_payload(tmp_path):
    class CaptureProvider:
        calls = []

        async def complete(self, messages, **kwargs):
            self.calls.extend(messages)
            if "支持状态" in messages[0]["content"]:
                # A model may repeat an intent quoted from history. It is not a
                # current request and may not override a confirmed preference.
                return Completion(
                    '{"wants":["draft"],"wants_evidence":["帮我写"],"evidence":["帮我写"]}',
                    None, "fake",
                )
            return await OfflineProvider().complete(messages, **kwargs)

    provider = CaptureProvider()
    config = Settings(_env_file=None, mode="remote", auth_db=tmp_path / "auth.db",
                      model="fake", api_key="fixture", api_base="https://example.test/v1",
                      provider_label="fixture", provider_privacy_url="https://example.test/privacy")
    with TestClient(create_app(config, provider=provider)) as client:
        alice = account(client, "alice")
        prefer(client, alice, "support", "clarify")
        secret_fact = "PRIVATE_FACT_743"
        prefer(client, alice, "fact", secret_fact)
        assert client.post("/support/turn", headers=alice, json={
            "message": EXAM_LISTEN, "arm": "both",
        }).status_code == 503
        assert not provider.calls
        result = support(client, alice, EXAM_LISTEN, external_consent=True, history=[
            {"role": "user", "content": "帮我写一条给家里人的回复。"},
            {"role": "assistant", "content": "这是之前的草稿。"},
        ])
        assert result["strategy"] == "clarify"
        assert result["personalization"]["notes"][0]["value"] == secret_fact
        payloads = json.dumps(provider.calls, ensure_ascii=False)
        assert secret_fact not in payloads and "confirmed_memory" not in payloads
        assert "personal_feedback" not in payloads
