"""Loader / schema tests for the knowledge-base retrieval layer.

The fixture (``fixtures/kb_fixture.jsonl``) is fictional test data: it exists
to exercise every validation and filter branch, not to be cited as a source.
"""

import json
import time
from pathlib import Path

import pytest

from app.kb import (
    KBEntry,
    KBLoadError,
    KnowledgeBase,
    RetrievalResult,
    load_config,
    load_kb,
    load_manifest,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FIXTURE_KB = FIXTURES / "kb_fixture.jsonl"
REAL_KB = Path(__file__).resolve().parents[1] / "data" / "kb" / "kb_v1.jsonl"
REAL_MANIFEST = Path(__file__).resolve().parents[1] / "data" / "kb" / "manifest.json"

FIXTURE_IDS = [
    "KB-LST-001",
    "KB-LST-002",
    "KB-LST-003",
    "KB-LST-004",
    "KB-BND-001",
    "KB-BND-002",
    "KB-BND-003",
    "KB-CNF-001",
    "KB-CNF-002",
    "KB-CNF-003",
    "KB-RES-001",
    "KB-RES-002",
]


def _fixture_rows():
    return [json.loads(line) for line in FIXTURE_KB.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_lines(tmp_path, rows):
    path = tmp_path / "kb.jsonl"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return load_kb(path)


def test_public_interface_is_importable():
    from app.kb import load_kb as public_load_kb
    from app.kb import retrieve as public_retrieve

    assert callable(public_load_kb) and callable(public_retrieve)


def test_loads_fixture_in_file_order():
    kb = load_kb(FIXTURE_KB)
    assert isinstance(kb, KnowledgeBase)
    assert len(kb) == len(FIXTURE_IDS)
    assert kb.ids() == FIXTURE_IDS
    assert all(isinstance(entry, KBEntry) for entry in kb)
    assert [entry.id for entry in kb] == FIXTURE_IDS
    assert kb.path == FIXTURE_KB


def test_get_returns_entry_or_none():
    kb = load_kb(FIXTURE_KB)
    entry = kb.get("KB-BND-001")
    assert entry is not None and entry.category == "boundary"
    assert kb.get("KB-XXX-999") is None
    assert kb.get("not-an-id") is None
    assert "KB-RES-001" in kb and "KB-LST-010" not in kb


def test_fixture_is_schema_valid_with_expected_counts():
    kb = load_kb(FIXTURE_KB)
    assert kb.category_counts() == {"listening": 4, "boundary": 3, "conflict": 3, "resource": 2}
    assert kb.review_counts()["unreviewed"] == 1
    assert kb.verified_count == 11
    stats = kb.stats()
    assert stats["entries"] == 12 and stats["excluded_by_review"] == 0


def test_usable_defaults_exclude_unverified_and_internal_only():
    kb = load_kb(FIXTURE_KB)
    usable_ids = [entry.id for entry in kb.usable()]
    assert "KB-RES-002" not in usable_ids  # internal_only
    assert "KB-CNF-002" not in usable_ids  # unreviewed
    assert "KB-BND-002" in usable_ids  # permission_needed is citable
    assert len(usable_ids) == 10

    with_unreviewed = [entry.id for entry in kb.usable(allow_unreviewed=True)]
    assert "KB-CNF-002" in with_unreviewed
    assert len(with_unreviewed) == 11

    public_only = kb.usable(allow_authorization={"public_citation"})
    assert {entry.id for entry in public_only} == set(usable_ids) - {"KB-BND-002"}


def test_usable_never_accepts_internal_only():
    kb = load_kb(FIXTURE_KB)
    with pytest.raises(ValueError, match="internal_only"):
        kb.usable(allow_authorization={"internal_only"})
    with pytest.raises(ValueError, match="unknown authorization"):
        kb.usable(allow_authorization={"made_up"})


def test_missing_file_is_loud(tmp_path):
    with pytest.raises(KBLoadError) as info:
        load_kb(tmp_path / "does_not_exist.jsonl")
    assert info.value.line_no is None
    assert "not found" in str(info.value)


def test_bad_json_row_reports_line_and_id(tmp_path):
    rows = [json.dumps(_fixture_rows()[0], ensure_ascii=False), '{"id": "KB-LST-999", "category": "listening"']
    with pytest.raises(KBLoadError) as info:
        _load_lines(tmp_path, rows)
    assert info.value.line_no == 2
    assert info.value.entry_id == "KB-LST-999"
    text = str(info.value)
    assert ":2:" in text and "KB-LST-999" in text and "invalid JSON" in text


def test_bad_json_row_without_id_reports_line(tmp_path):
    with pytest.raises(KBLoadError) as info:
        _load_lines(tmp_path, ["{not json at all}"])
    assert info.value.line_no == 1
    assert info.value.entry_id is None


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda row: row["source"].update(url="http://example.org/x"), "https"),
        (lambda row: row.update(text="字" * 301), "text"),
        (lambda row: row.update(forbidden_triggers=[]), "forbidden_triggers"),
        (lambda row: row.update(id="KB-BND-009"), "does not match category"),
        (lambda row: row.update(category="unknown"), "category"),
        (lambda row: row.update(use_for=["publish"]), "use_for"),
        (lambda row: row.update(extra_field=1), "extra_field"),
        (lambda row: row.update(text_kind="paraphrase", notes=""), "notes"),
        (lambda row: row["source"].update(authorization="internal"), "authorization"),
    ],
)
def test_schema_violations_are_loud_and_located(tmp_path, mutate, needle):
    row = _fixture_rows()[0]
    mutate(row)
    with pytest.raises(KBLoadError) as info:
        _load_lines(tmp_path, [json.dumps(row, ensure_ascii=False)])
    assert info.value.line_no == 1
    assert info.value.entry_id == row.get("id")
    assert needle in str(info.value)


def test_duplicate_ids_are_rejected(tmp_path):
    row = _fixture_rows()[0]
    with pytest.raises(KBLoadError) as info:
        _load_lines(tmp_path, [json.dumps(row, ensure_ascii=False)] * 2)
    assert info.value.line_no == 2
    assert "duplicate id" in str(info.value)


def test_blank_lines_are_ignored_but_an_empty_file_is_valid(tmp_path):
    rows = [json.dumps(_fixture_rows()[0], ensure_ascii=False), "", "   "]
    kb = _load_lines(tmp_path, rows)
    assert len(kb) == 1

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    assert len(load_kb(empty)) == 0


def test_allowed_review_filter_records_skips(tmp_path):
    kb = load_kb(FIXTURE_KB, allowed_review={"unreviewed"})
    assert kb.ids() == ["KB-CNF-002"]
    assert len(kb.excluded_by_review) == 11
    assert kb.get("KB-LST-001") is None

    with pytest.raises(ValueError, match="unknown review_status"):
        load_kb(FIXTURE_KB, allowed_review={"verified"})
    with pytest.raises(ValueError, match="must not be empty"):
        load_kb(FIXTURE_KB, allowed_review=set())


def test_config_defaults_match_contract():
    config = load_config()
    assert config.min_score == 0.18
    assert config.limit == 4
    assert config.keyword_weight == 0.6 and config.cosine_weight == 0.4
    assert "expert_reviewed" in config.allowed_review_status
    assert "internal_only" not in config.allowed_authorization
    # Contract synonym groups: exam/upgrade, boundary/refusal, hotline/resource,
    # listening/venting, communication/timing.
    assert "说不" in config.synonyms["拒绝"]
    assert "边界" in config.synonyms["拒绝"]
    assert "保研" in config.synonyms["考研"]
    assert "心理援助" in config.synonyms["热线"]
    assert "倾诉" in config.synonyms["吐槽"]
    assert "冷静后" in config.synonyms["时机"]


def test_config_internal_only_is_rejected():
    from app.kb import RetrievalConfig

    with pytest.raises(ValueError, match="internal_only"):
        RetrievalConfig(allowed_authorization=["internal_only"])
    with pytest.raises(ValueError, match="must be 1.0"):
        RetrievalConfig(keyword_weight=0.7, cosine_weight=0.7)
    with pytest.raises(KBLoadError, match="not found"):
        load_config(Path("definitely-missing-config.json"))


def test_manifest_accepts_produced_format_and_aliases(tmp_path):
    counts = {"listening": 4, "boundary": 3, "conflict": 3, "resource": 2}
    produced = {
        "kb_version": "kb_v1",
        "generated_at": "2026-11-01T00:00:00+08:00",
        "total_entries": 12,
        "counts": counts,
        "review_status_counts": {"source_verified": 12, "expert_reviewed": 0, "unreviewed": 0},
        "expert_reviewer": None,
        "unreviewed_ids": [],
        "sources": [
            {
                "key": "S01",
                "publisher": "示例机构（测试 fixture，非真实来源）",
                "title": "示例文档",
                "url": "https://example.org/fixture/kb/lst-001",
                "final_url": "https://example.org/fixture/kb/lst-001",
                "published": "2026-01-01",
                "authorization": "public_citation",
                "http_ok": True,
                "http_status": 200,
                "entries": 1,
            }
        ],
        "notes": ["测试用"],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(produced, ensure_ascii=False), encoding="utf-8")
    manifest = load_manifest(path)
    assert manifest.version == "kb_v1"
    assert manifest.total == 12
    assert manifest.expert_reviewed_count == 0
    assert manifest.counts == counts
    assert manifest.sources[0].url.startswith("https://")

    # Plain aliases stay accepted for hand-written manifests.
    aliased = {
        "version": "1.0",
        "generated_at": "2026-11-01T00:00:00+08:00",
        "counts": counts,
        "total": 12,
        "sources": [],
    }
    path.write_text(json.dumps(aliased, ensure_ascii=False), encoding="utf-8")
    assert load_manifest(path).total == 12

    broken = dict(produced)
    broken["counts"] = {"listening": 4}
    path.write_text(json.dumps(broken, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(KBLoadError, match="missing categories"):
        load_manifest(path)

    mismatched = dict(produced, total_entries=99)
    path.write_text(json.dumps(mismatched, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(KBLoadError, match="counts sum"):
        load_manifest(path)

    dishonest = dict(produced, expert_reviewed=1)
    path.write_text(json.dumps(dishonest, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(KBLoadError, match="expert_reviewed"):
        load_manifest(path)


def _load_with_retry(loader, path):
    """The curator writes kb_v1.jsonl in place while both tasks run; a single
    transient read during that write must not look like a data bug."""
    last_error = None
    for _ in range(3):
        try:
            return loader(path)
        except KBLoadError as error:
            last_error = error
            if "invalid JSON" not in str(error):
                raise
            time.sleep(0.25)
    raise last_error


@pytest.mark.skipif(not REAL_KB.is_file(), reason="kb_v1.jsonl not produced by kb-curator yet")
def test_real_knowledge_base_loads_when_present():
    """Integration guard: whatever kb-curator produces must load via this
    schema. The 80-150 / >=20-per-category shape is asserted only once the
    curator's build has reached the contract volume (the file grows in place
    while both tasks run in parallel)."""
    kb = _load_with_retry(load_kb, REAL_KB)
    assert len(kb) > 0
    assert all(entry.forbidden_triggers for entry in kb)
    assert all(entry.source.url.startswith("https://") for entry in kb)
    assert all(entry.review_status in {"unreviewed", "source_verified", "expert_reviewed"} for entry in kb)
    assert kb.get(kb.ids()[0]) is not None
    if len(kb) >= 80:
        assert 80 <= len(kb) <= 150, f"contract wants 80-150 entries, got {len(kb)}"
        counts = kb.category_counts()
        assert all(counts[category] >= 20 for category in counts), counts


@pytest.mark.skipif(not REAL_MANIFEST.is_file(), reason="manifest.json not produced yet")
def test_real_manifest_is_parseable_and_honest():
    manifest = load_manifest(REAL_MANIFEST)
    assert set(manifest.counts) == {"listening", "boundary", "conflict", "resource"}
    assert manifest.expert_reviewed_count == 0, "no expert review has happened; the count must stay 0"
    assert all(source.url.startswith("https://") for source in manifest.sources)
    if REAL_KB.is_file():
        assert manifest.total == len(load_kb(REAL_KB))


def test_retrieval_result_model_is_reachable_from_package():
    # pipeline-dev imports RetrievalResult from app.kb; keep it public.
    assert RetrievalResult.__name__ == "RetrievalResult"
