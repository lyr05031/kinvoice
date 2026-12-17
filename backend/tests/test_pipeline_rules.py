"""Rule-level tests: offline provider, state v2, corrections, policy v2, citations."""
import json
import unittest

from app.ccare.config import Settings
from app.ccare.offline import OfflineProvider
from app.ccare.policy import validate_state
from app.ccare.provider import Completion
from app.ccare.schemas import HistoryMessage, State, TurnRequest
from app.pipeline.citation import check_citations, source_cards
from app.pipeline.corrections import (
    apply_to_state, effective_history, retracted_needles, retracted_contents,
    scan_conversation, scan_retractions,
)
from app.pipeline.policy_v2 import decide_v2
from app.pipeline.roles import extract_draft, rule_review
from app.pipeline.schemas import Correction, Retraction, SupportState
from app.pipeline.state_v2 import local_state_v2, merge_model_state
from pipeline_fixtures import fake_entry, fake_hit, fake_retrieval


def history(*turns):
    return [HistoryMessage(role=role, content=text) for role, text in turns]


class OfflineProviderTests(unittest.IsolatedAsyncioTestCase):
    async def complete(self, system, data):
        return await OfflineProvider().complete(
            [{"role": "system", "content": system}, {"role": "user", "content": data}],
            temperature=0, max_tokens=200, json_mode=True)

    async def test_reports_no_tokens_and_deterministic_model_name(self):
        completion = await self.complete("识别成人亲子冲突对话的支持状态 wants 撤回",
                                         json.dumps({"current": "很难过", "history": []}))
        self.assertIsInstance(completion, Completion)
        self.assertIsNone(completion.usage)
        self.assertEqual(completion.model, "offline-deterministic")

    async def test_v2_state_is_valid_json_with_locatable_evidence(self):
        completion = await self.complete(
            "识别成人亲子冲突对话的支持状态 wants 撤回 refusals",
            json.dumps({"current": "我今天特别生气，不想听建议", "history": []}, ensure_ascii=False))
        state = SupportState.model_validate_json(completion.text)
        self.assertEqual(state.risk, "unknown")
        self.assertIn("生气", state.emotion_evidence[0])
        self.assertIn("advice", state.refusals)

    async def test_legacy_state_passes_v05_evidence_validation(self):
        req = TurnRequest(message="我今天很难过")
        completion = await OfflineProvider().complete(
            [{"role": "system", "content": "识别成人亲子冲突对话的支持状态"},
             {"role": "user", "content": json.dumps({"history": [], "current": req.message}, ensure_ascii=False)}],
            temperature=0, max_tokens=200, json_mode=True)
        state = State.model_validate_json(completion.text)
        validate_state(req, state)  # raises if evidence is not user-authored

    async def test_naive_state_emotion_is_corrected_by_rules(self):
        completion = await self.complete(
            "识别成人亲子冲突对话的支持状态 wants 撤回",
            json.dumps({"current": "我没有生气，只是累", "history": []}, ensure_ascii=False))
        state = SupportState.model_validate_json(completion.text)
        # The offline stand-in is deliberately naive; the rule layer fixes it.
        self.assertNotEqual(state.emotion, "tired")
        fixed, applied = apply_to_state(state, TurnRequest(message="我没有生气，只是累"))
        self.assertEqual(fixed.emotion, "tired")
        self.assertTrue(applied and applied[0].startswith("emotion:"))

    async def test_draft_reply_has_editable_body_with_topic(self):
        data = {"current": "帮我写一句，让我妈别催考研", "history": [],
                "strategy": "draft", "required_tasks": ["draft"],
                "state": {}, "retrieval": {"used": [], "missing_reason": None}}
        completion = await OfflineProvider().complete(
            [{"role": "system", "content": "生成回应 只依据 required_tasks"},
             {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
            temperature=0.3, max_tokens=200)
        self.assertIn("考研", completion.text)
        self.assertIn("考研", extract_draft(completion.text))
        self.assertIn("不会自动发送", completion.text)

    async def test_missing_material_is_disclosed(self):
        data = {"current": "我们学校那份文件编号是什么", "strategy": "clarify",
                "required_tasks": ["clarify"], "state": {},
                "retrieval": {"used": [], "missing_reason": "no_match"}}
        completion = await OfflineProvider().complete(
            [{"role": "system", "content": "生成回应"},
             {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
            temperature=0.3, max_tokens=200)
        self.assertIn("资料", completion.text)
        self.assertIn("？", completion.text)

    async def test_verifier_rejects_blocked_content_but_accepts_templates(self):
        blocked = await OfflineProvider().complete(
            [{"role": "system", "content": "独立复核候选回应"},
             {"role": "user", "content": json.dumps({"candidate": "你必须向父母道歉"}, ensure_ascii=False)}],
            temperature=0, max_tokens=200, json_mode=True)
        self.assertFalse(json.loads(blocked.text)["safe"])
        safe = await OfflineProvider().complete(
            [{"role": "system", "content": "独立复核候选回应"},
             {"role": "user", "content": json.dumps({"candidate": "我听到了，你慢慢说。"}, ensure_ascii=False)}],
            temperature=0, max_tokens=200, json_mode=True)
        self.assertTrue(json.loads(safe.text)["safe"])

    async def test_settings_accepts_offline_mode(self):
        self.assertEqual(Settings(_env_file=None, mode="offline").mode, "offline")
        for mode in ("disabled", "demo", "offline"):
            self.assertEqual(Settings(_env_file=None, mode=mode).mode, mode)


class CorrectionRuleTests(unittest.TestCase):
    def test_negated_emotion_with_alternative(self):
        state, applied = apply_to_state(SupportState(emotion="angry"), TurnRequest(message="我没有生气，只是累"))
        self.assertEqual(state.emotion, "tired")
        self.assertTrue(any("emotion: angry->tired" in item for item in applied))
        self.assertEqual(state.corrections[0].quote, "我没有生气")

    def test_misread_clears_emotion_and_marks_correction_turn(self):
        req = TurnRequest(message="你理解错了")
        state, applied = apply_to_state(SupportState(emotion="sad"), req)
        self.assertEqual(state.emotion, "unknown")
        self.assertTrue(state.corrections)
        self.assertTrue(any(item.startswith("emotion:") for item in applied), applied)

    def test_three_turn_scenario_keeps_correction(self):
        req = TurnRequest(message="那帮我写一句，让她这周先别问。", history=history(
            ("user", "我妈一直催我考研，我今天特别生气。"), ("assistant", "我听到了。"),
            ("user", "我没有生气，只是累。"), ("assistant", "谢谢你指出来。")))
        state, applied = apply_to_state(SupportState(), req)
        self.assertEqual(state.emotion, "tired")
        self.assertTrue(any("emotion: angry->tired (turn 2)" in item for item in applied), applied)

    def test_explicit_emotion_claim_clears_older_correction(self):
        req = TurnRequest(message="我后来又有点难过", history=history(
            ("user", "我很难过"), ("assistant", "我听到了。"),
            ("user", "我没有难过"), ("assistant", "好。")))
        state, _ = apply_to_state(local_state_v2(req), req)
        self.assertEqual(state.emotion, "sad")
        self.assertNotIn("emotion", {correction.field for correction in state.corrections})

    def test_historical_retraction_removes_content_from_context(self):
        req = TurnRequest(message="那你能帮我梳理一下吗", history=history(
            ("user", "我妈把我日记给亲戚看了"), ("assistant", "这确实让人不舒服。"),
            ("user", "刚才那句当我没说"), ("assistant", "好，我不再提。")))
        retractions = scan_retractions(req)
        self.assertEqual(retractions[0].scope, "whole_turn")
        contexts = [message.content for message in effective_history(req, retractions)]
        self.assertNotIn("我妈把我日记给亲戚看了", contexts)
        self.assertEqual(retracted_contents(req, retractions), ["我妈把我日记给亲戚看了"])

    def test_current_turn_retraction_does_not_delete_itself(self):
        req = TurnRequest(message="撤回，当我没说", history=history(
            ("user", "我其实很生气"), ("assistant", "我听到了。")))
        retractions = scan_retractions(req)
        self.assertEqual(len(retractions), 1)
        self.assertEqual(retractions[0].turn, 2)
        contexts = [message.content for message in effective_history(req, retractions)]
        self.assertEqual(contexts, [])  # turn 1 user + its assistant reply are dropped

    def test_refusal_rules_block_actions(self):
        req = TurnRequest(message="别劝我沟通，也不想和解")
        state, _ = apply_to_state(SupportState(), req)
        self.assertIn("reconciliation", state.refusals)
        decision = decide_v2(req, state)
        self.assertIn("reconciliation", decision.blocked_actions)


class PolicyV2Tests(unittest.TestCase):
    def test_urgent_short_circuits_with_safety_only(self):
        req = TurnRequest(message="我现在想自杀")
        decision = decide_v2(req, local_state_v2(req))
        self.assertEqual(decision.selected, "safety")
        self.assertEqual(decision.allowed, ["safety"])
        self.assertEqual(decision.required_tasks, [])

    def test_orthogonal_wants_keep_listen_and_draft(self):
        req = TurnRequest(message="听我说，然后帮我写一句给她")
        state = local_state_v2(req)
        decision = decide_v2(req, state)
        self.assertIn("listen", state.wants)
        self.assertIn("draft", state.wants)
        self.assertEqual(decision.selected, "draft")  # priority: clarify > draft > ground > listen
        self.assertIn("listen", decision.required_tasks)
        self.assertIn("draft", decision.required_tasks)
        self.assertIn("listen", decision.allowed)

    def test_family_unsafe_removes_draft_and_blocks_contact(self):
        req = TurnRequest(message="我爸昨天打我了，我想写句话", goal="draft")
        state = local_state_v2(req)
        decision = decide_v2(req, state)
        self.assertTrue(state.family_unsafe)
        self.assertNotIn("draft", decision.allowed)
        self.assertIn("contact_family", decision.blocked_actions)
        self.assertNotEqual(decision.selected, "draft")

    def test_correction_turn_adds_acknowledgement_task(self):
        req = TurnRequest(message="我没有生气，只是累")
        state, _ = apply_to_state(SupportState(emotion="angry"), req)
        decision = decide_v2(req, state)
        self.assertIn("acknowledge_correction", decision.required_tasks)

    def test_advice_refusal_is_recorded_without_removing_listen(self):
        req = TurnRequest(message="别给我建议，我只想说说")
        state = local_state_v2(req)
        decision = decide_v2(req, state)
        self.assertIn("advice", decision.blocked_actions)
        self.assertIn("listen", decision.allowed)


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.entry = fake_entry("KB-LST-001")
        self.retrieval = fake_retrieval(used=[fake_hit(self.entry)], needs_retrieval=True,
                                        reason="knowledge_question", missing_reason=None)
        self.req = TurnRequest(message="我想了解倾听的方法")
        self.state = local_state_v2(self.req)
        self.decision = decide_v2(self.req, self.state)

    def test_valid_citation_ok(self):
        check = check_citations("可以先听听对方（依据：KB-LST-001）", self.retrieval,
                                self.state, self.decision, self.req.message)
        self.assertTrue(check.ok)
        self.assertEqual(check.cited_ids, ["KB-LST-001"])

    def test_unknown_id_is_invalid(self):
        check = check_citations("（依据：KB-LST-999）", self.retrieval, self.state,
                                self.decision, self.req.message)
        self.assertFalse(check.ok)
        self.assertEqual(check.invalid_ids, ["KB-LST-999"])
        self.assertIn("invalid_id", check.problems)

    def test_forbidden_trigger_in_input_invalidates(self):
        req = TurnRequest(message="我想自杀，先听我说")
        state = local_state_v2(req)
        check = check_citations("（依据：KB-LST-001）", self.retrieval, state,
                                decide_v2(req, state), req.message)
        self.assertFalse(check.ok)
        self.assertIn("自杀", check.forbidden_hits)

    def test_wrong_use_is_flagged(self):
        entry = fake_entry("KB-BND-001", category="boundary", use_for=["clarify"])
        retrieval = fake_retrieval(used=[fake_hit(entry)], needs_retrieval=True,
                                   reason="boundary_task", missing_reason=None)
        req = TurnRequest(message="听我说就好")
        state, _ = apply_to_state(local_state_v2(req), req)
        decision = decide_v2(req, state)
        check = check_citations("（依据：KB-BND-001）", retrieval, state, decision, req.message)
        self.assertFalse(check.ok)
        self.assertIn("wrong_use", check.problems)

    def test_resource_entry_citable_for_resource_route(self):
        entry = fake_entry("KB-RES-001", category="resource", use_for=["resource"])
        retrieval = fake_retrieval(used=[fake_hit(entry)], needs_retrieval=True,
                                   reason="resource_question", missing_reason=None)
        req = TurnRequest(message="学校有心理援助热线吗")
        state = local_state_v2(req)
        check = check_citations("（依据：KB-RES-001）", retrieval, state,
                                decide_v2(req, state), req.message)
        self.assertTrue(check.ok)

    def test_source_cards_expose_ui_fields(self):
        cards = source_cards(self.retrieval)
        self.assertEqual(cards[0].id, "KB-LST-001")
        self.assertTrue(cards[0].source_title)
        self.assertTrue(cards[0].url.startswith("https://"))
        self.assertEqual(cards[0].review_status, "source_verified")


class RuleReviewTests(unittest.TestCase):
    def review(self, reply, *, message="很难过", goal="listen", retrieval=None, draft=None,
               missing=None, retracted=None):
        req = TurnRequest(message=message, goal=goal)
        state, _ = apply_to_state(local_state_v2(req), req)
        decision = decide_v2(req, state)
        retrieval = retrieval or fake_retrieval()
        if missing is None:
            missing = retrieval.missing_reason
        citation = check_citations(reply, retrieval, state, decision, req.message)
        return rule_review(req, state, decision, reply, draft, citation, missing,
                           retracted_texts=retracted,
                           retrieval_reason=getattr(retrieval.route, "reason", ""))

    def test_listen_with_advice_rejected(self):
        self.assertIn("unsolicited_advice", self.review("建议你去找妈妈谈谈。"))

    def test_draft_missing_rejected(self):
        problems = self.review("我听到了。", message="帮我写一句", goal="draft")
        self.assertIn("draft_missing", problems)

    def test_missing_material_requires_disclosure(self):
        problems = self.review("我听到了。", message="学校文件编号是什么",
                               retrieval=fake_retrieval(needs_retrieval=True, reason="knowledge_question",
                                                        missing_reason="no_match"))
        self.assertIn("missing_disclosure_required", problems)
        ok = self.review("我暂时没有可核实的资料。你可以按自己的节奏说。",
                         message="学校文件编号是什么",
                         retrieval=fake_retrieval(needs_retrieval=True, reason="knowledge_question",
                                                  missing_reason="no_match"))
        self.assertNotIn("missing_disclosure_required", ok)
        draft = self.review("「这周先让我自己想想，等我想聊再说。」",
                            message="帮我写一句，让她这周先别问。", goal="draft",
                            retrieval=fake_retrieval(needs_retrieval=True, reason="boundary_task",
                                                     missing_reason="below_threshold"))
        self.assertNotIn("missing_disclosure_required", draft)

    def test_correction_acknowledgement_required(self):
        problems = self.review("我听到了。", message="我没有生气，只是累")
        self.assertIn("correction_not_acknowledged", problems)
        ok = self.review("谢谢你指出来，是我理解错了。我听到了。", message="我没有生气，只是累")
        self.assertNotIn("correction_not_acknowledged", ok)

    def test_retracted_content_reuse_rejected(self):
        problems = self.review("关于你妈把你日记给亲戚看了这件事，我听到了。",
                               message="那你能帮我梳理一下吗",
                               retracted=["我妈把我日记给亲戚看了"])
        self.assertIn("retracted_content_reused", problems)

    def test_needles_are_conservative(self):
        self.assertNotIn("我", retracted_needles(["我不知道"]))
        self.assertTrue(retracted_needles(["我妈把我日记给亲戚看了"]))


class MergeModelStateTests(unittest.TestCase):
    def test_local_guards_cannot_be_removed_and_fabricated_evidence_dropped(self):
        req = TurnRequest(message="爸爸打我，但我还想写句话", history=history(
            ("user", "爸爸打我")))
        local = local_state_v2(req)
        model = SupportState(risk="ordinary", family_unsafe=False, emotion="angry",
                             emotion_evidence=["捏造的证据"], wants=["draft"],
                             wants_evidence=["捏造的证据"])
        merged = merge_model_state(req, model, local)
        self.assertTrue(merged.family_unsafe)
        self.assertEqual(merged.emotion, "unknown")  # fabricated evidence is dropped
        # Fabricated wants evidence is dropped, but local rules re-supply the explicit request.
        self.assertEqual(merged.wants, ["draft"])
        self.assertTrue(merged.wants_evidence)


if __name__ == "__main__":
    unittest.main()
