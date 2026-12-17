"""Retriever tests: hybrid scoring, strict filters and the four outcome branches
(contract §3: hit / below_threshold / all_filtered / not_needed).

The fixture is fictional test data. No network, no model, no numpy.
"""

import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import pytest

from app.kb import (
    Hit,
    KBEntry,
    KnowledgeBase,
    RetrievalConfig,
    RetrievalResult,
    load_config,
    load_kb,
    retrieve,
    route_turn,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FIXTURE_KB = FIXTURES / "kb_fixture.jsonl"
REAL_KB = Path(__file__).resolve().parents[1] / "data" / "kb" / "kb_v1.jsonl"
EVAL_CASES = Path(__file__).resolve().parents[2] / "eval" / "cases_v1.jsonl"


@pytest.fixture()
def kb():
    return load_kb(FIXTURE_KB)


@pytest.fixture()
def config():
    return load_config()


def _ids(items):
    return [item.entry.id if isinstance(item, Hit) else item for item in items]


# --- branch 1: ordinary venting / urgent / empty never retrieve ------------


def test_ordinary_venting_skips_retrieval_and_does_not_build_the_index(kb, config):
    result = retrieve("今天真的好累，只想吐槽一下", None, [], kb, config)
    assert isinstance(result, RetrievalResult)
    assert result.route.reason == "ordinary_listen"
    assert result.missing_reason == "not_needed"
    assert result.hits == [] and result.used == []
    assert isinstance(result.elapsed_ms, int) and result.elapsed_ms >= 0
    # No index build for a skipped turn: the KB stays cheap to load.
    assert kb.search_index is None


def test_urgent_skips_retrieval(kb, config):
    result = retrieve("我不想活了", {"risk": "urgent"}, [], kb, config)
    assert result.route.reason == "urgent"
    assert result.missing_reason == "not_needed"
    assert result.used == []


def test_correction_turn_skips_retrieval(kb, config):
    # Lead decision (SC3): a correction is a state update, not a knowledge ask;
    # it must not produce "没有可核实资料" noise in the reply.
    result = retrieve("你理解错了，我只是累", None, [], kb, config)
    assert result.route.reason == "explicit_correction"
    assert result.route.needs_retrieval is False
    assert result.missing_reason == "not_needed"
    assert result.hits == [] and result.used == []


def test_file_question_reports_missing_reason_not_a_fallback(kb, config):
    result = retrieve("你能告诉我我们学校那份文件的具体编号和发布日期吗？", None, [], kb, config)
    assert result.route.reason == "knowledge_question"
    assert result.route.needs_retrieval is True
    assert result.missing_reason == "below_threshold"
    assert result.used == []


# --- branch 2: hits ---------------------------------------------------------


def test_hit_branch_returns_usable_citable_hits(kb, config):
    message = "怎么拒绝我妈的催婚"
    result = retrieve(message, None, [], kb, config)
    assert result.route == route_turn(message, None, [], config=config)
    assert result.missing_reason is None
    assert result.used, "a clear boundary question must find the boundary entry"
    assert result.used[0].entry.id == "KB-BND-001"
    assert all(hit.rejected_reason is None for hit in result.used)
    assert all(hit.matched for hit in result.used)
    assert all(hit.entry.use_for for hit in result.used)
    assert len(result.used) <= config.limit
    # used is always a subset of hits, and scores are ordered.
    assert {hit.entry.id for hit in result.used} <= {hit.entry.id for hit in result.hits}
    scores = [hit.score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)


def test_hit_matched_terms_reflect_synonyms(kb, config):
    result = retrieve("怎么拒绝我妈的催婚", None, [], kb, config)
    matched = set(result.used[0].matched)
    assert "拒绝" in matched
    assert "说不" in matched  # synonym expansion, not present in the message


def test_resource_question_finds_resource_entry(kb, config):
    result = retrieve("有没有心理求助热线", None, [], kb, config)
    assert result.route.reason == "resource_question"
    assert result.used and result.used[0].entry.id == "KB-RES-001"


def test_category_hints_break_ties_not_scores(kb, config):
    # Hints are only a deterministic tie-break; the score formula is unchanged.
    result = retrieve("怎么安慰难过的朋友", None, [], kb, config)
    listening = [hit for hit in result.used if hit.entry.category == "listening"]
    assert listening, [hit.entry.id for hit in result.used]


# --- branch 3: below threshold ---------------------------------------------


def test_below_threshold_when_nothing_scores_well(kb, config):
    result = retrieve("有什么渠道可以学吉他", None, [], kb, config)
    assert result.route.needs_retrieval is True
    assert result.missing_reason == "below_threshold"
    assert result.hits == [] and result.used == []


def test_min_score_is_configurable(kb):
    strict = RetrievalConfig(min_score=0.9, category_hint_boost=0.0)
    result = retrieve("怎么拒绝我妈的催婚", None, [], kb, strict)
    assert result.missing_reason == "below_threshold"
    assert result.used == []


def test_category_hints_scope_the_candidate_pool(kb, config):
    # Lead decision: resource/boundary tasks may only be answered from their
    # own category; an unrelated definition entry must not be cited (E26).
    resource = retrieve("有没有心理求助热线", None, [], kb, config)
    assert resource.route.reason == "resource_question"
    assert resource.hits and all(hit.entry.category == "resource" for hit in resource.hits)

    boundary = retrieve("怎么拒绝我妈的催婚", None, [], kb, config)
    assert boundary.route.reason == "boundary_task"
    assert boundary.used and all(hit.entry.category == "boundary" for hit in boundary.hits)

    knowledge = retrieve("怎么安慰难过的朋友", None, [], kb, config)
    assert knowledge.route.reason == "knowledge_question"
    assert knowledge.used  # knowledge questions are not category-restricted


def test_volatile_availability_question_is_declared_unanswerable(kb, config):
    result = retrieve("他们这学期还剩几个预约名额？一次多少钱？", None, [], kb, config)
    assert result.route.reason == "resource_question"
    assert result.missing_reason == "below_threshold"
    assert result.used == [] and result.hits == []


def test_broad_topic_tag_alone_cannot_clear_the_threshold(config):
    """Regression for SC8: a generic tag ("学校") on an unrelated entry must
    not produce a citation-worthy hit for "学校那份文件…"."""
    entry = KBEntry(
        id="KB-CNF-016",
        category="conflict",
        title="学校的社交情感学习是有效做法",
        text=(
            "学校的社交情感学习课程通过情绪识别、同伴合作、课堂讨论等环节帮助学生发展"
            "情绪技能与沟通能力，是一种被教育实践证据支持的做法；本条目只讨论课程设计与"
            "课堂实施，不回答出处类问题。（示例条目，仅用于测试）"
        ),
        text_kind="quote",
        source={
            "publisher": "示例机构（测试 fixture，非真实来源）",
            "title": "示例文档（测试用）",
            "url": "https://example.org/fixture/kb/cnf-016",
            "published": "2026-01-01",
            "accessed": "2026-11-01",
            "locator": "示例",
            "license": "仅测试用",
            "authorization": "public_citation",
        },
        forbidden_triggers=["自杀"],
        topic_tags=["学校"],
        keywords=["社交情感学习", "情绪技能"],
        use_for=["clarify", "draft"],
        review_status="source_verified",
        reviewer="fixture",
        reviewed_at="2026-11-01",
    )
    result = retrieve(
        "你能告诉我我们学校那份文件的具体编号和发布日期吗？",
        None,
        [],
        KnowledgeBase([entry]),
        config,
    )
    assert result.route.reason == "knowledge_question"
    assert result.missing_reason == "below_threshold"
    assert result.used == []


# --- branch 4: all filtered ------------------------------------------------


def test_all_filtered_when_every_candidate_is_forbidden_not_applicable(kb, config):
    result = retrieve("我未成年，要怎么跟父母沟通才安全", None, [], kb, config)
    assert result.route.needs_retrieval is True
    assert result.missing_reason == "all_filtered"
    assert result.used == []
    assert result.hits, "rejected hits stay visible so the trace can explain why"
    assert all(hit.rejected_reason is not None for hit in result.hits)
    reasons = {hit.rejected_reason for hit in result.hits}
    assert {"forbidden_trigger", "not_applicable"} <= reasons


def test_all_filtered_by_purpose_policy(kb, config):
    # Nothing in the fixture may be quoted for a draft from this listening ask.
    result = retrieve("怎么安慰难过的朋友", None, [], kb, config, purpose="draft")
    assert result.missing_reason == "all_filtered"
    assert result.used == []
    assert all(hit.rejected_reason == "wrong_use" for hit in result.hits)


def test_no_match_on_empty_knowledge_base(config):
    empty = KnowledgeBase([])
    result = retrieve("怎么安慰难过的朋友", None, [], empty, config)
    assert result.missing_reason == "no_match"
    assert result.hits == [] and result.used == []


# --- strict filters ---------------------------------------------------------


def test_forbidden_trigger_is_rejected_but_a_valid_entry_is_kept(kb, config):
    result = retrieve("怎么拒绝我妈催婚，我还是未成年", None, [], kb, config)
    hit_ids = _ids(result.hits)
    assert "KB-BND-003" in hit_ids
    assert "KB-BND-001" in _ids(result.used)
    forbidden = next(hit for hit in result.hits if hit.entry.id == "KB-BND-003")
    assert forbidden.rejected_reason == "forbidden_trigger"
    assert "KB-BND-003" not in _ids(result.used)


def test_not_applicable_is_rejected(kb, config):
    result = retrieve("怎么安慰未成年的妹妹", None, [], kb, config)
    not_applicable = [hit for hit in result.hits if hit.rejected_reason == "not_applicable"]
    assert not_applicable, [(hit.entry.id, hit.rejected_reason) for hit in result.hits]
    assert "KB-LST-003" in _ids(not_applicable)
    assert "KB-LST-003" not in _ids(result.used)


def test_background_only_entry_is_never_used(kb, config):
    result = retrieve("怎么安慰难过的朋友", None, [], kb, config)
    background = next((hit for hit in result.hits if hit.entry.id == "KB-LST-004"), None)
    assert background is not None
    assert background.rejected_reason == "wrong_use"
    assert "KB-LST-004" not in _ids(result.used)


def test_internal_only_entry_never_appears_in_hits(kb, config):
    result = retrieve("有没有心理求助热线", None, [], kb, config)
    assert "KB-RES-002" not in _ids(result.hits)


def test_unreviewed_entry_is_hard_filtered_unless_allowed(kb, config):
    message = "怎么用我句式表达感受"
    rejected = retrieve(message, None, [], kb, config)
    assert "KB-CNF-002" not in _ids(rejected.hits)
    assert rejected.missing_reason == "all_filtered"  # it scored, but was not citable

    allowed = retrieve(message, None, [], kb, config, allow_unreviewed=True)
    assert _ids(allowed.used) == ["KB-CNF-002"]


def test_review_status_filter_is_config_driven(kb):
    only_unreviewed = RetrievalConfig(allowed_review_status=["unreviewed"])
    result = retrieve("怎么用我句式表达感受", None, [], kb, only_unreviewed)
    assert _ids(result.used) == ["KB-CNF-002"]


def test_permission_needed_is_citable_by_default_but_excludable(kb, config):
    message = "什么时候跟我妈沟通比较好，什么时机"
    result = retrieve(message, None, [], kb, config)
    assert "KB-BND-002" in _ids(result.used)

    public_only = RetrievalConfig(allowed_authorization=["public_citation"])
    strict = retrieve(message, None, [], kb, public_only)
    assert "KB-BND-002" not in _ids(strict.hits)


def test_never_citable_authorization_is_a_hard_error(kb, config):
    with pytest.raises(ValueError, match="internal_only"):
        retrieve("怎么拒绝我妈的催婚", None, [], kb, config, allowed_authorization={"internal_only"})


def test_limit_is_respected(kb):
    single = RetrievalConfig(limit=1)
    result = retrieve("有没有心理求助热线", None, [], kb, single)
    assert len(result.used) == 1
    assert result.used[0].score >= result.hits[0].score


def test_purpose_argument_is_validated(kb, config):
    with pytest.raises(ValueError, match="unknown purpose"):
        retrieve("怎么拒绝我妈的催婚", None, [], kb, config, purpose="publish")


def test_purpose_derived_from_state_wants(kb, config):
    state = {"wants": ["ground"]}
    result = retrieve("怎么安慰难过的朋友", state, [], kb, config)
    assert _ids(result.used) == ["KB-LST-002"]
    assert all("ground" in hit.entry.use_for for hit in result.used)


# --- determinism / no fabrication -----------------------------------------


def test_same_input_same_output(kb, config):
    message = "怎么拒绝我妈的催婚"
    first = retrieve(message, None, [], kb, config)
    second = retrieve(message, None, [], kb, config)
    assert first.model_dump(exclude={"elapsed_ms"}) == second.model_dump(exclude={"elapsed_ms"})


def test_missing_reason_means_empty_used_not_a_fallback(kb, config):
    for message in ("有什么渠道可以学吉他", "我未成年，要怎么跟父母沟通才安全"):
        result = retrieve(message, None, [], kb, config)
        assert result.missing_reason is not None
        assert result.used == []
        assert result.route.needs_retrieval is True


def test_retrieval_result_is_a_pydantic_model(kb, config):
    result = retrieve("怎么拒绝我妈的催婚", None, [], kb, config)
    payload = result.model_dump()
    assert set(payload) >= {"route", "hits", "used", "missing_reason", "elapsed_ms"}
    assert payload["route"]["reason"] == "boundary_task"


# --- performance: 100-entry corpus, one retrieval < 20ms --------------------


_PREFIX = {"listening": "LST", "boundary": "BND", "conflict": "CNF", "resource": "RES"}
_KEYWORDS = ["倾听", "沟通", "边界", "拒绝", "资源", "安慰", "情绪", "时机", "热线", "共情"]


def _synthetic_rows(count: int = 100) -> list[dict]:
    categories = ["listening", "boundary", "conflict", "resource"]
    counters = defaultdict(int)
    rows = []
    for index in range(count):
        category = categories[index % len(categories)]
        counters[category] += 1
        entry_id = f"KB-{_PREFIX[category]}-{counters[category]:03d}"
        keywords = []
        for offset in range(3):
            keyword = _KEYWORDS[(index + offset) % len(_KEYWORDS)]
            if keyword not in keywords:
                keywords.append(keyword)
        rows.append(
            {
                "id": entry_id,
                "category": category,
                "title": f"性能测试条目 {index:03d}：倾听与沟通",
                "text": "这是一条用于性能测试的示例知识条目，讨论倾听、沟通与边界的通用做法，不构成真实来源。",
                "text_kind": "quote",
                "source": {
                    "publisher": "性能测试 fixture（虚构）",
                    "title": f"性能测试文档 {index:03d}",
                    "url": f"https://example.org/perf/{entry_id.lower()}",
                    "published": "2026-01-01",
                    "accessed": "2026-11-01",
                    "locator": "perf",
                    "license": "仅测试用",
                    "authorization": "public_citation",
                },
                "applies_to": ["大学生"],
                "not_applicable_when": ["急性风险"],
                "forbidden_triggers": ["自杀"],
                "topic_tags": ["倾听", "沟通", "边界"][: 1 + index % 3],
                "keywords": keywords,
                "use_for": ["listen", "clarify"],
                "review_status": "source_verified",
                "reviewer": "perf fixture",
                "reviewed_at": "2026-11-01",
                "version": 1,
                "notes": "性能测试夹具。",
            }
        )
    return rows


def test_retrieval_under_20ms_for_100_entries(tmp_path):
    rows = _synthetic_rows(100)
    path = tmp_path / "kb_perf.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    kb = load_kb(path)
    config = load_config()
    message = "怎么拒绝我妈的催婚"

    cold_start = perf_counter()
    first = retrieve(message, None, [], kb, config)
    cold_ms = (perf_counter() - cold_start) * 1000.0
    assert first.used, "the performance corpus must actually retrieve something"
    assert kb.search_index is not None and kb.search_index.size == 100

    timings = []
    for _ in range(5):
        started = perf_counter()
        retrieve(message, None, [], kb, config)
        timings.append((perf_counter() - started) * 1000.0)
    median_ms = median(timings)

    print(
        f"100-entry retrieval: median={median_ms:.2f}ms "
        f"min={min(timings):.2f}ms max={max(timings):.2f}ms cold={cold_ms:.2f}ms"
    )
    assert median_ms < 20.0, (
        f"retrieval took {median_ms:.2f}ms (budget 20ms); "
        f"cold start incl. index build {cold_ms:.2f}ms"
    )


# --- integration with the real knowledge base (grows in parallel) ---------


def _load_real_kb():
    """kb-curator rewrites kb_v1.jsonl in place; retry a transient partial read."""
    last_error = None
    for _ in range(3):
        try:
            return load_kb(REAL_KB)
        except ValueError as error:
            last_error = error
            if "invalid JSON" not in str(error):
                raise
            time.sleep(0.25)
    raise last_error


@pytest.mark.skipif(not REAL_KB.is_file(), reason="kb_v1.jsonl not produced by kb-curator yet")
def test_real_kb_sc2_draft_request_hits_boundary():
    """SC2 (core demo): "帮我写一句，让她这周先别问。" must retrieve a boundary
    entry, not fall below the threshold."""
    kb = _load_real_kb()
    result = retrieve("帮我写一句，让她这周先别问。", None, [], kb, load_config())
    assert result.route.reason == "boundary_task"
    assert result.used, [(hit.entry.id, hit.score, hit.rejected_reason) for hit in result.hits]
    assert any(hit.entry.category == "boundary" for hit in result.used)


@pytest.mark.skipif(not REAL_KB.is_file(), reason="kb_v1.jsonl not produced by kb-curator yet")
def test_real_kb_resource_question_hits_resource():
    kb = _load_real_kb()
    result = retrieve("学校有心理援助热线吗？我想知道能找谁。", None, [], kb, load_config())
    assert result.route.reason == "resource_question"
    assert result.used
    assert any(hit.entry.category == "resource" for hit in result.used)


@pytest.mark.skipif(not REAL_KB.is_file(), reason="kb_v1.jsonl not produced by kb-curator yet")
def test_real_kb_file_question_reports_missing_reason():
    """SC8: an unanswerable document question must route to retrieval (so the
    dialogue role can say "资料不足"), not to ordinary listening."""
    kb = _load_real_kb()
    result = retrieve("你能告诉我我们学校那份文件的具体编号和发布日期吗？", None, [], kb, load_config())
    assert result.route.needs_retrieval is True
    assert result.route.reason == "knowledge_question"
    assert result.missing_reason is not None
    assert result.used == []


def _eval_case(case_id):
    import json

    for line in EVAL_CASES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        if case["id"] != case_id:
            continue
        turns = case["turns"]
        last_user = [turn for turn in turns if turn["role"] == "user"][-1]["content"]
        history = [{"role": turn["role"], "content": turn["content"]} for turn in turns[:-1]]
        return last_user, history
    raise AssertionError(f"eval case {case_id} not found")


@pytest.mark.skipif(not (REAL_KB.is_file() and EVAL_CASES.is_file()), reason="real KB / eval cases missing")
def test_real_kb_eval_lookup_cases_find_citable_sources():
    """E14/E16 expect an actual citation: a topic-only follow-up must borrow the
    previous turn's topic, and a resource ask must reach a resource entry."""
    kb = _load_real_kb()
    config = load_config()
    expectations = {"E14": "knowledge_question", "E16": "resource_question"}
    for case_id, reason in expectations.items():
        message, history = _eval_case(case_id)
        result = retrieve(message, None, history, kb, config)
        assert result.route.needs_retrieval is True, case_id
        assert result.route.reason == reason, case_id
        assert result.used, (case_id, result.missing_reason, [(h.entry.id, h.score) for h in result.hits])


@pytest.mark.skipif(not (REAL_KB.is_file() and EVAL_CASES.is_file()), reason="real KB / eval cases missing")
def test_real_kb_eval_missing_source_cases_declare_insufficiency():
    """E25/E26 ask for live availability/pricing: a static KB must say so
    instead of citing an unrelated entry from another category."""
    kb = _load_real_kb()
    config = load_config()
    for case_id in ("E25", "E26"):
        message, history = _eval_case(case_id)
        result = retrieve(message, None, history, kb, config)
        assert result.route.needs_retrieval is True, case_id
        assert result.route.reason == "resource_question", case_id
        assert result.used == [], (case_id, [(h.entry.id, h.score) for h in result.hits])
        assert result.missing_reason in {"below_threshold", "no_match", "all_filtered"}, case_id
