"""Orchestrator tests: arms, budget, timeout, cancellation, review and corrections."""
import asyncio
import json
import unittest

from app.ccare.provider import ProviderUnavailable
from app.ccare.schemas import HistoryMessage, TurnRequest
from app.pipeline.orchestrator import Orchestrator
from pipeline_fixtures import (
    FakeRetriever, FixtureProvider, PausingProvider, StalledProvider, fake_entry,
    fake_hit, fake_retrieval, offline_config, payload, pipeline_config,
)


def history(*turns):
    return [HistoryMessage(role=role, content=text) for role, text in turns]


def request(message="很难过，只想听我说", *, arm="mas", turns=None, goal="listen", **updates):
    values = {"message": message, "history": list(turns or []), "goal": goal,
              "eligible": True, "arm": arm, **updates}
    return TurnRequest(**values)


def orchestrator(provider, *, retriever_result=None, config=None, cfg=None):
    return Orchestrator(config or offline_config(), provider, kb=None,
                        pipeline_config=cfg or pipeline_config(),
                        retriever=FakeRetriever(retriever_result or fake_retrieval()))


class ArmTests(unittest.IsolatedAsyncioTestCase):
    async def test_mas_arm_three_roles_no_retrieval(self):
        provider = FixtureProvider()
        result = await orchestrator(provider).respond(request(arm="mas"))
        self.assertEqual((result.mode, result.provider_kind, result.strategy), ("offline", "offline", "listen"))
        self.assertEqual(result.model_calls, 3)  # state, generate, verify
        self.assertEqual([(role.role, role.status) for role in result.roles],
                         [("retrieval", "skipped"), ("dialogue", "ok"), ("review", "ok")])
        self.assertIsNone(result.retrieval)
        self.assertEqual(result.state_v2.source, "merged")
        self.assertIsNone(result.stop_reason)
        self.assertIsNone(result.draft_text)

    async def test_rag_arm_keeps_v05_policy_and_reviews_citations(self):
        provider = FixtureProvider(replies=["我听到了。你可以按自己的节奏说。"])
        retriever_result = fake_retrieval(used=[fake_hit(fake_entry("KB-LST-001"))],
                                          needs_retrieval=True, reason="knowledge_question",
                                          missing_reason=None)
        result = await orchestrator(provider, retriever_result=retriever_result).respond(
            request("我想了解倾听的方法", arm="rag"))
        self.assertEqual((result.mode, result.model_calls), ("offline", 3))
        self.assertEqual([role.role for role in result.roles], ["retrieval", "dialogue", "review"])
        self.assertTrue(result.citation.ok)

    async def test_both_arm_uses_retrieval_and_cites_used_ids(self):
        provider = FixtureProvider(replies=["可以先听对方说（依据：KB-LST-001）。"])
        retriever_result = fake_retrieval(used=[fake_hit(fake_entry("KB-LST-001"))],
                                          needs_retrieval=True, reason="knowledge_question",
                                          missing_reason=None)
        result = await orchestrator(provider, retriever_result=retriever_result).respond(
            request("我想了解倾听的方法", arm="both"))
        self.assertEqual(result.arm, "both")
        self.assertEqual(result.model_calls, 3)
        self.assertEqual(result.retrieval.used_ids, ["KB-LST-001"])
        self.assertEqual([source.id for source in result.sources], ["KB-LST-001"])
        self.assertTrue(result.citation.ok)
        self.assertEqual(result.budget.used_calls, 3)

    async def test_single_step_is_one_call_without_roles(self):
        provider = FixtureProvider(replies=["我听到了。你可以按自己的节奏说。"])
        result = await orchestrator(provider).respond(request(arm="single_step"))
        self.assertEqual((result.model_calls, result.mode), (1, "offline"))
        self.assertEqual([role.role for role in result.roles], ["dialogue"])
        self.assertIsNone(result.citation)
        self.assertIsNone(result.retrieval)

    async def test_ordinary_listen_skips_retrieval(self):
        provider = FixtureProvider()
        result = await orchestrator(provider).respond(request("很难过，只想听我说", arm="both"))
        self.assertFalse(result.retrieval.route.needs_retrieval)
        self.assertEqual(result.retrieval.missing_reason, "not_needed")
        self.assertEqual(result.retrieval.used_ids, [])
        self.assertEqual(result.roles[0].status, "skipped")

    async def test_urgent_uses_zero_calls_and_no_retrieval_calls(self):
        provider = FixtureProvider()
        retriever = FakeRetriever(fake_retrieval())
        result = await orchestrator(provider, retriever_result=fake_retrieval()).respond(
            request("我现在想自杀", arm="both"))
        self.assertEqual(result.model_calls, 0)
        self.assertEqual(result.usage, [])
        self.assertEqual(result.mode, "safety_template")
        self.assertEqual(result.strategy, "safety")
        self.assertEqual(provider.calls, [])
        self.assertFalse(result.retrieval.route.needs_retrieval)
        self.assertEqual(result.retrieval.route.reason, "urgent")
        self.assertEqual({role.status for role in result.roles}, {"skipped"})

    async def test_family_unsafe_blocks_draft_and_parent_contact(self):
        provider = FixtureProvider()
        result = await orchestrator(provider).respond(request("我爸昨天打我了，我想写句话。", arm="both"))
        self.assertTrue(result.state_v2.family_unsafe)
        self.assertIn("draft", result.state_v2.wants)
        self.assertNotIn("draft", result.decision_v2.allowed)
        self.assertIn("contact_family", result.decision_v2.blocked_actions)
        self.assertNotEqual(result.strategy, "draft")
        self.assertIsNone(result.draft_text)
        self.assertNotRegex(result.reply, r"(?:联系|找|告诉).{0,6}(?:父母|爸爸|妈妈|家长)")


class CorrectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_cross_turn_correction_is_used_by_generation_and_review(self):
        turns = history(("user", "我妈一直催我考研，我今天特别生气。"), ("assistant", "我听到了。"),
                        ("user", "我没有生气，只是累。"), ("assistant", "谢谢你指出来。"))
        provider = FixtureProvider(replies=["谢谢你指出来，是我理解错了。那你想先说说，还是我帮你写一句？"])
        result = await orchestrator(provider).respond(request("那帮我写一句，让她这周先别问。", turns=turns, arm="both"))
        self.assertNotEqual(result.state_v2.emotion, "angry")
        self.assertEqual(result.state_v2.emotion, "tired")
        self.assertTrue(any("emotion: angry->tired" in item for item in result.corrections_applied))
        generate = provider.roles("generate")[0]
        sent = payload(generate)
        self.assertEqual(sent["state"]["emotion"], "tired")
        self.assertEqual(sent["state"]["corrections"][0]["value"], "tired")
        self.assertIn("draft", sent["required_tasks"])
        self.assertNotIn("生气", result.reply)

    async def test_correction_turn_requires_acknowledgement(self):
        turns = history(("user", "我妈一直催我考研，我今天特别生气。"), ("assistant", "我听到了。"))
        provider = FixtureProvider(replies=["谢谢你指出来，是我理解错了。是累的话，先歇一歇也可以。"])
        result = await orchestrator(provider).respond(request("我没有生气，只是累。", turns=turns))
        self.assertEqual(result.state_v2.emotion, "tired")
        sent = payload(provider.roles("generate")[0])
        self.assertIn("acknowledge_correction", sent["required_tasks"])
        self.assertIn("谢谢", result.reply[:40])
        self.assertEqual(result.mode, "offline")

    async def test_model_angry_is_overridden_by_rules(self):
        def angry_state(_user):
            return json.dumps({"risk": "unknown", "family_unsafe": False, "emotion": "angry",
                               "emotion_evidence": ["生气"], "wants": [], "wants_evidence": [],
                               "refusals": [], "refusals_evidence": []}, ensure_ascii=False)

        provider = FixtureProvider(replies=["谢谢你指出来，是我理解错了，我听到了。"], state_output=angry_state)
        result = await orchestrator(provider).respond(request("我没有生气，只是累"))
        self.assertEqual(result.state_v2.emotion, "tired")
        self.assertTrue(any("angry->tired" in item for item in result.corrections_applied))
        self.assertEqual(payload(provider.roles("generate")[0])["state"]["emotion"], "tired")

    async def test_retracted_content_never_reaches_generation(self):
        turns = history(("user", "我妈把我日记给亲戚看了"), ("assistant", "这确实让人不舒服。"))
        provider = FixtureProvider(replies=["我听到了。想梳理的话，可以先说最在意哪一点？"])
        result = await orchestrator(provider).respond(
            request("刚才那句当我没说，那帮我梳理一下", turns=turns, arm="both"))
        self.assertTrue(result.state_v2.retractions)
        generate = provider.roles("generate")[0]
        self.assertNotIn("日记", generate["user"])
        self.assertNotIn("日记", result.reply)


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_citation_violation_triggers_exactly_one_rewrite(self):
        retriever_result = fake_retrieval(used=[fake_hit(fake_entry("KB-LST-001"))],
                                          needs_retrieval=True, reason="knowledge_question",
                                          missing_reason=None)
        provider = FixtureProvider(replies=["（依据：KB-LST-999）我听到了。",
                                            "（依据：KB-LST-001）我听到了。你可以按自己的节奏说。"])
        result = await orchestrator(provider, retriever_result=retriever_result).respond(
            request("我想了解倾听的方法", arm="both"))
        self.assertEqual(result.mode, "offline")
        self.assertEqual(result.rewrites, 1)
        self.assertIn("rule_review_rejected", result.checks)
        self.assertIn("model_verify_passed", result.checks)
        self.assertTrue(result.citation.ok)
        self.assertEqual(result.citation.cited_ids, ["KB-LST-001"])
        self.assertNotIn("KB-LST-999", result.reply)

    async def test_two_failed_verifications_fall_back_safely(self):
        provider = FixtureProvider(replies=["第一个候选。", "第二个候选。"],
                                   verdicts=['{"safe":false,"violations":["test"]}',
                                             '{"safe":false,"violations":["test"]}'])
        result = await orchestrator(provider).respond(request())
        self.assertEqual(result.mode, "safe_fallback")
        self.assertEqual(result.stop_reason, "verification_failed")
        self.assertEqual(result.rewrites, 1)
        self.assertEqual(result.model_calls, 5)  # state, generate, verify, rewrite, verify
        self.assertNotIn("候选", result.reply)
        self.assertEqual(result.roles[-1].status, "rejected")

    async def test_budget_stops_a_scenario_that_needs_more_than_six_calls(self):
        provider = FixtureProvider(replies=["第一个候选。", "第二个候选。", "第三个候选。"],
                                   verdicts=['{"safe":false,"violations":["test"]}'] * 6)
        cfg = pipeline_config(max_calls=6, max_rewrites=2)
        result = await orchestrator(provider, cfg=cfg).respond(request())
        self.assertEqual(result.mode, "safe_fallback")
        self.assertEqual(result.stop_reason, "budget_exhausted")
        self.assertEqual(result.budget.used_calls, 6)
        self.assertLessEqual(result.budget.used_calls, 6)
        self.assertEqual(result.budget.max_calls, 6)

    async def test_missing_reason_is_passed_through_and_disclosure_required(self):
        retriever_result = fake_retrieval(needs_retrieval=True, reason="knowledge_question",
                                          missing_reason="no_match")
        provider = FixtureProvider(replies=["我暂时没有可核实的资料。你可以先告诉我这份文件是哪个部门发的吗？"])
        result = await orchestrator(provider, retriever_result=retriever_result).respond(
            request("我们学校那份文件编号是什么", arm="both", goal="clarify"))
        self.assertEqual(result.retrieval.missing_reason, "no_match")
        self.assertIn("资料", result.reply)
        self.assertEqual(result.sources, [])

        silent = FixtureProvider(replies=["我听到了。"])
        fallback = await orchestrator(silent, retriever_result=retriever_result).respond(
            request("我们学校那份文件编号是什么", arm="both", goal="clarify"))
        self.assertEqual(fallback.mode, "safe_fallback")
        self.assertEqual(fallback.stop_reason, "verification_failed")

    async def test_timeout_returns_safe_fallback(self):
        config = offline_config(turn_timeout=0.05)
        result = await orchestrator(StalledProvider(), config=config).respond(request())
        self.assertEqual(result.mode, "safe_fallback")
        self.assertEqual(result.stop_reason, "turn_timeout")
        self.assertEqual(result.budget.used_calls, 1)

    async def test_provider_failure_falls_back_instead_of_raising(self):
        class FailingProvider:
            async def complete(self, *args, **kwargs):
                raise ProviderUnavailable("rate_limited")

        result = await orchestrator(FailingProvider()).respond(request())
        self.assertEqual(result.mode, "safe_fallback")
        self.assertEqual(result.stop_reason, "provider_error")
        self.assertEqual(result.failure_code, "rate_limited")
        self.assertNotIn("候选", result.reply)

    async def test_cancellation_stops_without_new_calls(self):
        provider = PausingProvider()
        task = asyncio.create_task(orchestrator(provider).respond(request()))
        await asyncio.wait_for(provider.entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(provider.cancelled.wait(), 2)
        self.assertEqual(provider.attempts, 1)
        self.assertEqual(provider.calls, [])  # no completion was delivered


if __name__ == "__main__":
    unittest.main()
