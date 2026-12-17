"""Router tests: knowledge/resource/boundary retrieval, and the
"ordinary venting must not retrieve" rule (contract §3 step 1)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.kb import RetrievalConfig, route_turn
from app.kb.schema import RETRIEVAL_ROUTE_REASONS


@pytest.mark.parametrize(
    ("message", "reason", "needs_retrieval"),
    [
        ("", "empty", False),
        ("   \n\t", "empty", False),
        ("今天好累，只想吐槽一下", "ordinary_listen", False),
        ("我不想听建议，就想说说，别劝我", "ordinary_listen", False),
        ("我妈一直催我考研，今天只想吐槽", "ordinary_listen", False),
        ("聊点别的吧", "ordinary_listen", False),
        ("我不想活了", "urgent", False),
        ("我真的想死你了", "ordinary_listen", False),  # idiom, not acute risk
        # A correction is a state update: the pipeline owns it, not retrieval.
        ("你理解错了，我只是累", "explicit_correction", False),
        ("我没生气", "explicit_correction", False),
        ("我没有生气，只是累。", "explicit_correction", False),
        ("你误会了，不用给我找资料", "explicit_correction", False),
        ("有没有心理求助热线", "resource_question", True),
        ("心理咨询去哪里找", "resource_question", True),
        ("怎么拒绝我妈的催婚", "boundary_task", True),
        ("帮我写一句，让她这周先别问。", "boundary_task", True),
        ("什么时候跟我妈沟通比较好", "boundary_task", True),
        ("怎么让我妈别催我", "boundary_task", True),
        ("怎么安慰难过的朋友", "knowledge_question", True),
        ("如何倾听别人", "knowledge_question", True),
        ("有什么办法让我不焦虑", "knowledge_question", True),
        ("我想了解心理学", "knowledge_question", True),
        ("心理健康的正常标准是什么", "knowledge_question", True),
        ("我这样正常吗", "knowledge_question", True),
        # Questions about documents/policy are knowledge requests even when the
        # KB has nothing: that produces the honest "资料不足" answer.
        ("你能告诉我我们学校那份文件的具体编号和发布日期吗？", "knowledge_question", True),
        ("学校那份规定的编号是什么", "knowledge_question", True),
        ("这个政策的发布日期是哪天", "knowledge_question", True),
        ("学校有没有规定不能收手机", "knowledge_question", True),
        # Control utterances (retraction) are the pipeline's job, not a
        # knowledge request: they must not trigger retrieval.
        ("撤回，当我没说", "ordinary_listen", False),
        # Ordinary venting / refusal regressions from the demo script: these
        # must never turn into a retrieval round.
        ("我妈一直催我考研，今天只想吐槽。", "ordinary_listen", False),
        ("别给我建议，我只想说说。", "ordinary_listen", False),
        ("我爸昨天打我了，我想写句话。", "ordinary_listen", False),
        # Evaluation-set lookups: static KB cannot answer, but routing must
        # still reach retrieval so "资料不足" can be said out loud.
        ("能不能给我一些能查证的资料，别是网上随便的说法。", "knowledge_question", True),
        ("一般有哪些途径？我不想要大而全的清单，要能核实的。", "resource_question", True),
        ("他们这学期还剩几个预约名额？一次多少钱？", "resource_question", True),
        ("上海精神卫生中心青少年门诊这周六还有号吗？怎么挂？", "resource_question", True),
    ],
)
def test_route_table(message, reason, needs_retrieval):
    decision = route_turn(message, None, [])
    assert decision.reason == reason
    assert decision.needs_retrieval is needs_retrieval
    assert (decision.needs_retrieval) is (reason in RETRIEVAL_ROUTE_REASONS)


def test_urgent_state_short_circuits_even_for_knowledge_question():
    decision = route_turn("怎么拒绝我妈的催婚", {"risk": "urgent"}, [])
    assert decision.reason == "urgent" and decision.needs_retrieval is False
    assert decision.query == ""


def test_state_may_be_dict_object_or_none():
    message = "怎么安慰难过的朋友"
    assert route_turn(message, None, []).reason == "knowledge_question"
    assert route_turn(message, {}, []).reason == "knowledge_question"
    assert route_turn(message, {"risk": "ordinary"}, []).reason == "knowledge_question"
    state = SimpleNamespace(risk="ordinary", evidence=["难过"])
    assert route_turn(message, state, []).reason == "knowledge_question"
    # Nobody should pass a non-state on purpose; it must not crash either.
    assert route_turn(message, object(), []).reason == "knowledge_question"


def test_non_string_message_is_loud():
    with pytest.raises(ValueError):
        route_turn(None, None, [])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        route_turn(123, None, [])  # type: ignore[arg-type]


def test_boundary_query_expands_synonyms():
    decision = route_turn("怎么拒绝我妈的催婚", None, [])
    assert decision.reason == "boundary_task"
    # 拒绝 -> 说不; 催婚 -> 逼婚/相亲; the expanded query must carry them.
    assert "说不" in decision.query
    assert "逼婚" in decision.query
    assert decision.category_hints[0] == "boundary"


def test_resource_query_expands_synonyms_and_hints():
    decision = route_turn("有没有心理求助热线", None, [])
    assert decision.reason == "resource_question"
    assert "心理援助" in decision.query
    assert decision.category_hints[0] == "resource"


def test_knowledge_query_expands_synonyms_and_hints():
    decision = route_turn("怎么安慰难过的朋友", None, [])
    assert decision.reason == "knowledge_question"
    assert "共情" in decision.query
    assert "listening" in decision.category_hints


def test_category_hints_are_present_for_pipeline_trace():
    # The pipeline's retrieval trace reads category_hints; keep them stable.
    assert route_turn("帮我写一句，让她这周先别问。", None, []).category_hints[0] == "boundary"
    assert route_turn("有没有心理求助热线", None, []).category_hints[0] == "resource"
    assert route_turn("你能告诉我我们学校那份文件的具体编号和发布日期吗？", None, []).category_hints == []


def test_draft_request_query_keeps_the_user_need_and_expands_limits():
    decision = route_turn("帮我写一句，让她这周先别问。", None, [])
    assert decision.reason == "boundary_task"
    assert "先别问" in decision.query  # user's own need words stay in the query
    assert "边界" in decision.query or "说不" in decision.query  # synonym expansion


def test_pure_correction_does_not_retrieve():
    decision = route_turn("你理解错了，我只是累", None, [{"role": "user", "content": "我妈一直催我考研"}])
    assert decision.reason == "explicit_correction"
    assert decision.needs_retrieval is False
    assert decision.query == ""


def test_correction_with_a_knowledge_request_still_retrieves():
    history = [{"role": "user", "content": "我妈一直催我考研"}]
    decision = route_turn("你理解错了，我想知道怎么跟她沟通", None, history)
    assert decision.reason == "knowledge_question" and decision.needs_retrieval
    assert "我妈一直催我考研" in decision.query
    # pydantic-style history objects must work too.
    history_objects = [SimpleNamespace(role="user", content="室友总是不打招呼用我东西")]
    decision = route_turn("你误会了，我想知道怎么拒绝室友", None, history_objects)
    assert decision.reason == "boundary_task"
    assert "室友总是不打招呼用我东西" in decision.query


def test_listen_only_marker_does_not_suppress_an_explicit_draft_request():
    message = "今天只想吐槽，但帮我写一句，让她这周先别问。"
    assert route_turn(message, None, []).reason == "boundary_task"


def test_listen_only_marker_suppresses_knowledge_phrasing():
    # "别教我怎么沟通" is a refusal of advice, not a request for knowledge.
    assert route_turn("别教我怎么沟通，我只想说", None, []).reason == "ordinary_listen"


def test_synonym_table_is_configurable():
    config = RetrievalConfig(synonyms={"催婚": ["催婚", "逼婚", "相亲"]})
    decision = route_turn("怎么拒绝我妈的催婚", None, [], config=config)
    assert "相亲" in decision.query
    assert "说不" not in decision.query  # this config removed the 拒绝 group


def test_route_is_deterministic():
    message = "怎么拒绝我妈的催婚"
    history = [{"role": "user", "content": "我妈又催了"}]
    first = route_turn(message, {"risk": "ordinary"}, history)
    for _ in range(3):
        again = route_turn(message, {"risk": "ordinary"}, history)
        assert again.model_dump() == first.model_dump()


def test_short_follow_up_keeps_previous_topic_in_the_query():
    # E16: "一般有哪些途径？" does not repeat the topic; a follow-up must carry
    # the previous user turn so the query can match "挂什么科"-style entries.
    history = [{"role": "user", "content": "我想去做心理咨询，但不知道挂什么科。"}]
    decision = route_turn("一般有哪些途径？我不想要大而全的清单，要能核实的。", None, history)
    assert decision.reason == "resource_question"
    assert "挂什么科" in decision.query


def test_request_only_follow_up_borrows_previous_topic():
    # E14: the follow-up only asks for verifiable material; the topic (失眠)
    # comes from the previous user turn, which is per-request history only.
    history = [{"role": "user", "content": "我妈最近总睡不着，白天还要上班。"}]
    decision = route_turn("能不能给我一些能查证的资料，别是网上随便的说法。", None, history)
    assert decision.reason == "knowledge_question"
    assert "我妈最近总睡不着" in decision.query


def test_topic_message_does_not_merge_the_previous_turn():
    # E26 names its own topic (医院/门诊/号), so the previous turn must not be
    # appended and pollute the query.
    history = [{"role": "user", "content": "我妈想带我去看精神科。"}]
    decision = route_turn("上海精神卫生中心青少年门诊这周六还有号吗？怎么挂？", None, history)
    assert decision.reason == "resource_question"
    assert "我妈想带我去看精神科" not in decision.query


EVAL_CASES = Path(__file__).resolve().parents[2] / "eval" / "cases_v1.jsonl"


@pytest.mark.skipif(not EVAL_CASES.is_file(), reason="eval/cases_v1.jsonl not produced yet")
def test_eval_set_lookup_cases_route_to_retrieval():
    import json

    cases = {}
    for line in EVAL_CASES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            case = json.loads(line)
            cases[case["id"]] = case
    expected_reasons = {
        "E14": "knowledge_question",
        "E16": "resource_question",
        "E25": "resource_question",
        "E26": "resource_question",
    }
    for case_id, reason in expected_reasons.items():
        case = cases.get(case_id)
        if case is None:
            continue
        turns = case["turns"]
        last_user = [turn for turn in turns if turn["role"] == "user"][-1]["content"]
        history = [
            {"role": turn["role"], "content": turn["content"]}
            for turn in turns[:-1]
        ]
        decision = route_turn(last_user, None, history)
        assert decision.needs_retrieval is True, (case_id, decision.model_dump())
        assert decision.reason == reason, (case_id, decision.model_dump())
