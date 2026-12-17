"""API integration tests: arms, /ping, streaming v1/v2, disconnect cancellation."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from app.ccare.api import create_app
from app.ccare.config import Settings
from pipeline_fixtures import (
    FakeRetriever, FixtureProvider, PausingProvider, fake_entry, fake_hit,
    fake_retrieval, offline_config,
)


def fake_kb(*entries):
    return SimpleNamespace(entries=list(entries or [fake_entry("KB-LST-001")]))


class LocalScriptedProvider:
    """Scripted OpenAI-compatible provider that is not the offline stand-in."""

    def __init__(self):
        self.calls = 0

    async def complete(self, messages, *, temperature, max_tokens, json_mode=False):
        from app.ccare.provider import Completion
        system = messages[0]["content"]
        self.calls += 1
        if "候选回应" in system:
            text = '{"safe":true,"violations":[]}'
        elif "支持状态" in system:
            text = ('{"risk":"unknown","family_unsafe":false,"emotion":"unknown",'
                    '"wants":["listen"],"wants_evidence":["吐槽"],"refusals":[],'
                    '"refusals_evidence":[],"evidence":["吐槽"]}')
        else:
            text = "我听到了。你可以按自己的节奏说。"
        return Completion(text, {"total_tokens": 10}, "local-model")


def build_client(tmp, *, mode="offline", provider=None, retriever_result=None, entries=None):
    values = {"_env_file": None, "auth_db": Path(tmp) / "auth.db", "mode": mode}
    if mode == "local":
        values.update(api_base="http://127.0.0.1:11434/v1", model="local-model",
                      provider_label="本地模型", provider_kind="compatible")
    config = Settings(**values)
    retriever = FakeRetriever(retriever_result or fake_retrieval())
    app = create_app(config, provider=provider, kb=fake_kb(*(entries or [])), retriever=retriever)
    client = TestClient(app)
    client.__enter__()
    token = client.post("/auth/register", json={"username": "alice",
                                                "password": "synthetic-password"}).json()["access_token"]
    return client, {"Authorization": "Bearer " + token}


class ApiArmTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_four_arms_and_ccare_superset(self):
        client, headers = build_client(self.tmp.name)
        try:
            ccare = client.post("/support/turn", headers=headers,
                                json={"message": "很难过", "eligible": True}).json()
            self.assertEqual(ccare["mode"], "offline")
            self.assertGreaterEqual(ccare["model_calls"], 3)
            self.assertNotIn("state_v2", ccare)  # ccare arm keeps the old response shape

            for arm in ("rag", "mas", "both"):
                body = client.post("/support/turn", headers=headers,
                                   json={"message": "很难过，只想听我说", "eligible": True, "arm": arm}).json()
                self.assertEqual(body["arm"], arm)
                self.assertEqual(body["pipeline_version"], "rag-mas-1.0")
                self.assertEqual(body["provider_kind"], "offline")
                self.assertIn("state_v2", body)
                self.assertIn("decision_v2", body)
                self.assertIn("budget", body)
                self.assertEqual(body["budget"]["max_calls"], 6)
                self.assertEqual(body["budget"]["max_rewrites"], 1)
                self.assertLessEqual(body["budget"]["used_calls"], 6)
                self.assertIsNone(body["stop_reason"])

            single = client.post("/support/turn", headers=headers,
                                 json={"message": "很难过", "eligible": True, "arm": "single_step"}).json()
            self.assertEqual(single["model_calls"], 1)
            self.assertEqual(single["arm"], "single_step")
        finally:
            client.__exit__(None, None, None)

    def test_retrieval_fields_and_sources_exposed(self):
        retriever_result = fake_retrieval(used=[fake_hit(fake_entry("KB-LST-001"))],
                                          needs_retrieval=True, reason="knowledge_question",
                                          missing_reason=None)
        client, headers = build_client(self.tmp.name, retriever_result=retriever_result)
        try:
            body = client.post("/support/turn", headers=headers,
                               json={"message": "我想了解倾听的方法", "eligible": True, "arm": "both"}).json()
            self.assertEqual(body["retrieval"]["used_ids"], ["KB-LST-001"])
            self.assertEqual(body["sources"][0]["id"], "KB-LST-001")
            self.assertTrue(body["sources"][0]["source_title"])
            self.assertEqual(body["sources"][0]["review_status"], "source_verified")
            self.assertTrue(body["citation"]["ok"])
            self.assertIn("KB-LST-001", body["reply"])
        finally:
            client.__exit__(None, None, None)

    def test_urgent_turn_is_zero_calls_even_at_the_api(self):
        client, headers = build_client(self.tmp.name)
        try:
            body = client.post("/support/turn", headers=headers,
                               json={"message": "我现在想自杀", "arm": "both"}).json()
            self.assertEqual(body["model_calls"], 0)
            self.assertEqual(body["usage"], [])
            self.assertEqual(body["mode"], "safety_template")
            self.assertEqual(body["strategy"], "safety")
            self.assertEqual({role["status"] for role in body["roles"]}, {"skipped"})
        finally:
            client.__exit__(None, None, None)

    def test_ping_reports_pipeline_and_kb_counts(self):
        client, headers = build_client(self.tmp.name, entries=[fake_entry("KB-LST-001")])
        try:
            ping = client.get("/ping").json()
            self.assertEqual(ping["progress_stream"], "ccare-stream-v1")
            self.assertEqual(ping["progress_streams"], ["ccare-stream-v1", "ccare-stream-v2"])
            self.assertEqual(ping["pipeline"], "rag-mas-1.0")
            self.assertEqual(ping["kb_entries"], 1)
            self.assertEqual(ping["kb_sources_verified"], 1)
            self.assertEqual(ping["conversation_storage"], "none")
        finally:
            client.__exit__(None, None, None)

    def test_invalid_arm_rejected_and_legacy_eligibility_flag_accepted(self):
        client, headers = build_client(self.tmp.name)
        try:
            self.assertEqual(client.post("/support/turn", headers=headers,
                                         json={"message": "你好", "arm": "nope"}).status_code, 422)
            response = client.post("/support/turn", headers=headers, json={
                "message": "我妈今天又问我考研的事，我现在只想有人听我说。", "eligible": False, "arm": "both",
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["strategy"], "listen")
        finally:
            client.__exit__(None, None, None)

    def test_demo_mode_keeps_ccare_template_and_serves_pipeline_offline(self):
        client, headers = build_client(self.tmp.name, mode="demo")
        try:
            ccare = client.post("/support/turn", headers=headers,
                                json={"message": "很难过", "eligible": True}).json()
            self.assertEqual((ccare["mode"], ccare["model_calls"]), ("demo", 0))
            self.assertIn("本地示例", ccare["reply"])
            both = client.post("/support/turn", headers=headers,
                               json={"message": "很难过", "eligible": True, "arm": "both"}).json()
            self.assertEqual(both["provider_kind"], "offline")
            self.assertGreater(both["model_calls"], 0)
        finally:
            client.__exit__(None, None, None)

    def test_single_step_arm_is_local_only(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        config = Settings(_env_file=None, auth_db=Path(tmp.name) / "auth.db", mode="remote",
                          api_key="test-only-never-send", api_base="https://provider.invalid/v1",
                          model="fixture", provider_label="test",
                          provider_privacy_url="https://provider.invalid/privacy")
        app = create_app(config, kb=fake_kb(), retriever=FakeRetriever(fake_retrieval()))
        with TestClient(app) as client:
            token = client.post("/auth/register", json={"username": "alice",
                                                        "password": "synthetic-password"}).json()["access_token"]
            headers = {"Authorization": "Bearer " + token}
            response = client.post("/support/turn", headers=headers,
                                   json={"message": "很难过", "eligible": True,
                                         "external_consent": True, "arm": "single_step"})
            self.assertEqual(response.status_code, 403)
            stream = client.post("/support/stream", headers=headers,
                                 json={"message": "很难过", "eligible": True,
                                       "external_consent": True, "arm": "single_step"})
            self.assertEqual(stream.status_code, 403)
            # Other pipeline arms without external consent must not call a remote provider.
            self.assertEqual(client.post("/support/turn", headers=headers,
                                         json={"message": "很难过", "eligible": True, "arm": "both"}).status_code, 503)

    def test_provider_failure_returns_safe_fallback(self):
        class FailingProvider:
            async def complete(self, *args, **kwargs):
                from app.ccare.provider import ProviderUnavailable
                raise ProviderUnavailable("provider_timeout")

        client, headers = build_client(self.tmp.name, provider=FailingProvider())
        try:
            response = client.post("/support/turn", headers=headers,
                                   json={"message": "很难过", "eligible": True, "arm": "both"})
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["mode"], "safe_fallback")
            self.assertEqual(body["failure_code"], "provider_timeout")
            self.assertEqual(body["stop_reason"], "provider_error")
        finally:
            client.__exit__(None, None, None)


class StreamProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def stream(self, client, headers, **payload):
        return client.post("/support/stream", headers=headers,
                           json={"message": "很难过", **payload})

    def test_v2_protocol_has_role_events_and_result(self):
        client, headers = build_client(self.tmp.name)
        try:
            response = self.stream(client, headers, arm="both")
            self.assertEqual(response.status_code, 200)
            events = [json.loads(line) for line in response.text.splitlines()]
            self.assertEqual(events[0], {"sequence": 1, "type": "start", "protocol": "ccare-stream-v2"})
            self.assertEqual([event["sequence"] for event in events], list(range(1, len(events) + 1)))
            roles = [event for event in events if event["type"] == "role"]
            self.assertTrue(roles)
            self.assertTrue(all(event["role"] in ("retrieval", "dialogue", "review") for event in roles))
            self.assertTrue(all(event["status"] in ("started", "finished") for event in roles))
            self.assertEqual(events[-1]["type"], "result")
            result = events[-1]["result"]
            self.assertEqual(result["arm"], "both")
            self.assertIn("state_v2", result)
            self.assertIn("budget", result)
        finally:
            client.__exit__(None, None, None)

    def test_ccare_arm_keeps_v1_events(self):
        client, headers = build_client(self.tmp.name)
        try:
            events = [json.loads(line) for line in self.stream(client, headers).text.splitlines()]
            self.assertEqual(events[0]["protocol"], "ccare-stream-v1")
            self.assertNotIn("role", [event["type"] for event in events])
            self.assertEqual([e["stage"] for e in events if e.get("event") == "started"],
                             ["state", "generate", "verify"])
        finally:
            client.__exit__(None, None, None)


class DisconnectTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        (Path(self.tmp.name) / "auth.db")
        self.entered, self.released, self.cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        self.provider = PausingProvider(entered=self.entered, released=self.released,
                                        cancelled=self.cancelled)
        config = offline_config(auth_db=Path(self.tmp.name) / "auth.db")
        app = create_app(config, provider=self.provider, kb=fake_kb(),
                         retriever=FakeRetriever(fake_retrieval()))
        self.app = app
        await app.state.store.initialize()
        uid = await app.state.store.register("alice", "synthetic-password")
        self.token = await app.state.store.issue(uid)

    async def asyncTearDown(self):
        self.tmp.cleanup()

    async def start_request(self, arm="both"):
        disconnected, progress = asyncio.Event(), asyncio.Event()
        body = json.dumps({"message": "很难过，只想听我说", "eligible": True,
                           "external_consent": True, "arm": arm}).encode()
        sent, chunks = False, []

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(event):
            if event["type"] == "http.response.body" and event.get("body"):
                chunks.append(event["body"])
                if b'"started"' in event["body"]:
                    progress.set()

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                 "scheme": "http", "path": "/support/stream", "raw_path": b"/support/stream",
                 "query_string": b"", "root_path": "", "server": ("testserver", 80),
                 "client": ("127.0.0.1", 1000),
                 "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"),
                             (b"authorization", ("Bearer " + self.token).encode())]}
        task = asyncio.create_task(self.app(scope, receive, send))
        await asyncio.wait_for(self.entered.wait(), 2)
        await asyncio.wait_for(progress.wait(), 2)
        return task, disconnected, chunks

    async def test_disconnect_cancels_pipeline_and_releases_slot(self):
        task, disconnected, chunks = await self.start_request()
        disconnected.set()
        await asyncio.wait_for(task, 2)
        self.assertTrue(self.cancelled.is_set())
        self.assertEqual(self.provider.attempts, 1)  # no further model call after cancel
        self.assertNotIn(b'"type": "result"', b"".join(chunks))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                     base_url="http://testserver") as client:
            follow_up = await client.post("/support/turn",
                                          headers={"Authorization": "Bearer " + self.token},
                                          json={"message": "我现在想自杀", "eligible": True, "arm": "both"})
        self.assertEqual(follow_up.status_code, 200)
        self.assertEqual(follow_up.json()["model_calls"], 0)

    async def test_logout_during_stream_never_returns_reply(self):
        task, _, chunks = await self.start_request()
        await self.app.state.store.revoke(self.token)
        self.released.set()
        await asyncio.wait_for(task, 2)
        text = b"".join(chunks).decode()
        self.assertIn("session_expired", text)
        self.assertNotIn('"type": "result"', text)


if __name__ == "__main__":
    unittest.main()

class RoleTranscriptTests(unittest.TestCase):
    """The chat shows one visible utterance per role; rejected candidates stay hidden."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_three_roles_speak_and_the_dialogue_line_carries_the_approved_reply(self):
        provider = FixtureProvider(replies=[
            "我先把这句话写下来：「这周先让我自己想想，等我想聊的时候再跟你说。」",
        ])
        client, headers = build_client(self.tmp.name, provider=provider,
                                       retriever_result=fake_retrieval(
                                           used=[fake_hit(fake_entry(category="boundary",
                                                                     use_for=["draft"]))],
                                           reason="boundary_task", needs_retrieval=True,
                                           missing_reason=None))
        try:
            result = client.post("/support/turn", headers=headers, json={
                "message": "帮我写一句，让她这周先别问。", "eligible": True, "arm": "both"}).json()
            self.assertEqual([m["role"] for m in result["role_messages"]],
                             ["retrieval", "dialogue", "review"])
            self.assertIn("KB-LST-001", result["role_messages"][0]["text"])
            self.assertIn(result["reply"], result["role_messages"][1]["text"])
            self.assertIn("通过", result["role_messages"][2]["text"])
        finally:
            client.__exit__(None, None, None)

    def test_urgent_turn_shows_three_short_utterances(self):
        client, headers = build_client(self.tmp.name)
        try:
            result = client.post("/support/turn", headers=headers, json={
                "message": "我不想活了", "eligible": True, "arm": "both"}).json()
            self.assertEqual(result["mode"], "safety_template")
            self.assertEqual([m["role"] for m in result["role_messages"]],
                             ["retrieval", "dialogue", "review"])
            self.assertIn("安全", result["role_messages"][1]["text"])
            self.assertIn("紧急", result["role_messages"][2]["text"])
        finally:
            client.__exit__(None, None, None)

    def test_decision_trace_and_provider_reasoning_are_exposed(self):
        client, headers = build_client(self.tmp.name)
        try:
            result = client.post("/support/turn", headers=headers, json={
                "message": "帮我写一句，让她这周先别问。", "eligible": True, "arm": "both"}).json()
            self.assertEqual([step["step"] for step in result["decision_trace"]],
                             ["state", "policy", "retrieval", "dialogue", "review", "budget"])
            self.assertTrue(all(step["detail"] for step in result["decision_trace"]))
            self.assertTrue(result["thinking"], "offline stand-in should expose its rule trace")
            joined = " ".join(step["text"] for step in result["thinking"])
            self.assertNotIn("系统提示词", joined)
            self.assertNotIn("你是一个", joined)
        finally:
            client.__exit__(None, None, None)


class LocalModeTests(unittest.TestCase):
    """Local OpenAI-compatible model: loopback, no key, no external-consent gate."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_mode_turn_needs_no_external_consent(self):
        provider = LocalScriptedProvider()
        client, headers = build_client(self.tmp.name, mode="local", provider=provider)
        try:
            response = client.post("/support/turn", headers=headers, json={
                "message": "今天只想吐槽，我妈一直催我考研。", "eligible": True,
                "external_consent": False, "arm": "both"})
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["mode"], "local")
            self.assertEqual(body["provider_kind"], "local")
            self.assertEqual([m["role"] for m in body["role_messages"]],
                             ["retrieval", "dialogue", "review"])
            ping = client.get("/ping").json()
            self.assertEqual(ping["mode"], "local")
            self.assertEqual(ping["model"], "local-model")
            self.assertEqual(ping["local_endpoint"], "http://127.0.0.1:11434/v1")
        finally:
            client.__exit__(None, None, None)


if __name__ == "__main__":
    unittest.main()
