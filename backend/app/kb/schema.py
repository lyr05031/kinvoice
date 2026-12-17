"""Strict pydantic v2 models for the KinVoice knowledge base (contract §2) and
the deterministic retrieval layer (contract §3).

Design rules that matter for the rest of the project:

* every model rejects unknown fields (``extra="forbid"``) so a typo in the
  JSONL data is a loud error instead of a silently dropped field;
* enums are closed (category / text_kind / use_for / review_status /
  authorization);
* ``KBEntry.id`` must agree with its category (``KB-LST-###`` for listening,
  ``KB-BND-###`` for boundary, ``KB-CNF-###`` for conflict,
  ``KB-RES-###`` for resource);
* matching vocabulary (``keywords``, ``topic_tags``, ``forbidden_triggers``)
  is normalised to lower case so every match is a cheap literal substring
  test -- no model interprets it;
* ``forbidden_triggers`` may never be empty: the contract requires every entry
  to state where it must not be used.

Zero model calls happen in this module; validation is pure and deterministic.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

# --- closed value sets -------------------------------------------------------

Category = Literal["listening", "boundary", "conflict", "resource"]
Authorization = Literal["public_citation", "permission_needed", "internal_only"]
ReviewStatus = Literal["unreviewed", "source_verified", "expert_reviewed"]
UseFor = Literal["listen", "clarify", "ground", "draft", "resource"]
TextKind = Literal["quote", "paraphrase"]
RouteReason = Literal[
    "ordinary_listen",
    "knowledge_question",
    "resource_question",
    "boundary_task",
    "explicit_correction",
    "urgent",
    "empty",
]
MissingReason = Literal["no_match", "below_threshold", "all_filtered", "not_needed"]
RejectedReason = Literal["forbidden_trigger", "not_applicable", "wrong_use"]

CATEGORY_VALUES: tuple[str, ...] = ("listening", "boundary", "conflict", "resource")
CATEGORY_PREFIX: dict[str, str] = {
    "listening": "LST",
    "boundary": "BND",
    "conflict": "CNF",
    "resource": "RES",
}
USE_FOR_VALUES: tuple[str, ...] = ("listen", "clarify", "ground", "draft", "resource")
REVIEW_STATUS_VALUES: tuple[str, ...] = (
    "unreviewed",
    "source_verified",
    "expert_reviewed",
)
# "expert_reviewed" only counts when a real expert signed off; it is allowed in
# the default citable set, the data itself must justify it.
ACTIVE_REVIEW_STATUSES: tuple[str, ...] = ("source_verified", "expert_reviewed")
AUTHORIZATION_VALUES: tuple[str, ...] = (
    "public_citation",
    "permission_needed",
    "internal_only",
)
# `internal_only` is never citable (contract §2).
CITABLE_AUTHORIZATIONS: tuple[str, ...] = ("public_citation", "permission_needed")
# Reasons that actually trigger retrieval. An explicit correction is a state
# update, not a knowledge request, so it is handled by the pipeline's
# correction rules and only retrieves when the same sentence also asks a
# knowledge/resource/boundary question (the reason is then that request type).
RETRIEVAL_ROUTE_REASONS: tuple[str, ...] = (
    "knowledge_question",
    "resource_question",
    "boundary_task",
)
ID_PATTERN = r"^KB-(LST|BND|CNF|RES)-\d{3}$"
MAX_TEXT_CHARS = 300
_MIN_SCORE_DIGITS = 6


class StrictModel(BaseModel):
    """Base model: unknown fields rejected, strings stripped."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        protected_namespaces=(),
    )


# --- shared validators -------------------------------------------------------


def _https_url(value: str) -> str:
    url = value.strip()
    if not url.lower().startswith("https://") or len(url) <= len("https://"):
        raise ValueError("url must be an absolute https:// URL")
    if any(ch.isspace() for ch in url):
        raise ValueError("url must not contain whitespace")
    return url


def _normalise_terms(values: list[str], *, lower: bool, field: str) -> list[str]:
    """Strip, reject empties, deduplicate (order preserved)."""
    normalised: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise ValueError(f"{field} items must be strings")
        term = item.strip()
        if not term:
            raise ValueError(f"{field} must not contain empty strings")
        key = term.lower() if lower else term
        if key in seen:
            continue
        seen.add(key)
        normalised.append(key if lower else term)
    return normalised


def _normalise_synonyms(value: dict[str, list[str]]) -> dict[str, list[str]]:
    """Lower-case keys, strip/deduplicate alternatives, reject unusable rows."""
    synonyms: dict[str, list[str]] = {}
    for key, alternatives in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("synonyms keys must be non-empty strings")
        clean_key = key.strip().lower()
        if isinstance(alternatives, str):  # tolerate a single string
            alternatives = [alternatives]
        if not isinstance(alternatives, (list, tuple)):
            raise ValueError(f"synonyms[{clean_key!r}] must be a list of strings")
        clean_alts: list[str] = []
        seen: set[str] = set()
        for alternative in alternatives:
            if not isinstance(alternative, str):
                raise ValueError(f"synonyms[{clean_key!r}] entries must be strings")
            term = alternative.strip().lower()
            if not term or term == clean_key or term in seen:
                continue
            seen.add(term)
            clean_alts.append(term)
        if not clean_alts:
            raise ValueError(f"synonyms[{clean_key!r}] must have at least one usable alternative")
        synonyms[clean_key] = clean_alts
    return synonyms


# --- knowledge base models (contract §2) ------------------------------------


class KBSource(StrictModel):
    """A verifiable source record. `url` must be https and actually resolvable
    by the curator; `authorization` says whether the entry may be cited."""

    publisher: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    published: str = Field(min_length=1)
    accessed: str = Field(min_length=1)
    locator: str = Field(min_length=1)
    license: str = Field(min_length=1)
    authorization: Authorization

    @field_validator("url")
    @classmethod
    def _valid_url(cls, value: str) -> str:
        return _https_url(value)


class KBEntry(StrictModel):
    """One JSONL row of ``kb_v1.jsonl``."""

    id: str = Field(pattern=ID_PATTERN)
    category: Category
    title: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    text_kind: TextKind
    source: KBSource
    applies_to: list[str] = Field(default_factory=list)
    not_applicable_when: list[str] = Field(default_factory=list)
    forbidden_triggers: list[str] = Field(min_length=1)
    topic_tags: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    use_for: list[UseFor] = Field(default_factory=list)
    review_status: ReviewStatus = "source_verified"
    reviewer: str = Field(min_length=1)
    reviewed_at: str = Field(min_length=1)
    version: int = Field(default=1, ge=1)
    notes: str = ""

    @field_validator("applies_to", "not_applicable_when")
    @classmethod
    def _human_phrases(cls, value: list[str]) -> list[str]:
        return _normalise_terms(value, lower=False, field="applies_to/not_applicable_when")

    @field_validator("forbidden_triggers", "topic_tags", "keywords")
    @classmethod
    def _matching_vocabulary(cls, value: list[str]) -> list[str]:
        return _normalise_terms(value, lower=True, field="matching vocabulary")

    @field_validator("use_for")
    @classmethod
    def _unique_use_for(cls, value: list[UseFor]) -> list[UseFor]:
        unique: list[UseFor] = []
        for item in value:
            if item not in unique:
                unique.append(item)
        return unique

    @model_validator(mode="after")
    def _contract_rules(self) -> "KBEntry":
        expected_prefix = CATEGORY_PREFIX[self.category]
        if not self.id.startswith(f"KB-{expected_prefix}-"):
            raise ValueError(
                f"id {self.id!r} does not match category {self.category!r} "
                f"(expected prefix KB-{expected_prefix}-)"
            )
        if self.text_kind == "paraphrase" and not self.notes.strip():
            raise ValueError("paraphrase entries must explain the rewrite in notes")
        return self

    # --- helpers used by the retriever -------------------------------------

    def search_text(self) -> str:
        """Text used for the character 2-gram TF-IDF document (contract §3)."""
        return f"{self.title} {self.text} {' '.join(self.keywords)}"


class ManifestSource(StrictModel):
    """One source record inside ``manifest.json``.

    The curator's manifest carries extra provenance (``key``, ``final_url``,
    ``http_status``, ``content_sha256``, ``entries`` ...). Those extra fields
    are accepted -- they are evidence, not noise -- while the fields the
    contract requires are validated.
    """

    model_config = ConfigDict(
        extra="allow",
        str_strip_whitespace=True,
        protected_namespaces=(),
    )

    publisher: str = Field(min_length=1)
    url: str = Field(min_length=1)
    published: str = Field(min_length=1)
    authorization: Authorization

    @field_validator("url")
    @classmethod
    def _valid_url(cls, value: str) -> str:
        return _https_url(value)


class KBManifest(StrictModel):
    """``backend/data/kb/manifest.json`` -- provenance summary written by the
    knowledge-base curator.

    Field names follow the produced file (``kb_version`` / ``total_entries`` /
    ``review_status_counts``) with plain aliases accepted, and unknown
    provenance keys are tolerated. The loader does not require the manifest,
    but it is validated when present so /ping style counts cannot drift from
    the JSONL.
    """

    model_config = ConfigDict(
        extra="allow",
        str_strip_whitespace=True,
        protected_namespaces=(),
        populate_by_name=True,
    )

    version: int | str = Field(
        default="kb_v1",
        validation_alias=AliasChoices("version", "kb_version"),
    )
    generated_at: str = Field(min_length=1)
    counts: dict[Category, int]
    sources: list[ManifestSource] = Field(default_factory=list)
    total: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("total", "total_entries"),
    )
    expert_reviewed: int = Field(default=0, ge=0)
    review_status_counts: dict[str, int] = Field(default_factory=dict)
    unreviewed_ids: list[str] = Field(default_factory=list)

    @field_validator("counts")
    @classmethod
    def _all_categories(cls, value: dict[str, int]) -> dict[str, int]:
        missing = [c for c in CATEGORY_VALUES if c not in value]
        if missing:
            raise ValueError(f"counts missing categories: {missing}")
        for name, count in value.items():
            if count < 0:
                raise ValueError(f"counts[{name!r}] must be >= 0")
        return value

    @model_validator(mode="after")
    def _total_matches_counts(self) -> "KBManifest":
        if self.total is not None and sum(self.counts.values()) != self.total:
            raise ValueError(
                f"total={self.total} but counts sum to {sum(self.counts.values())}"
            )
        declared = self.review_status_counts.get("expert_reviewed")
        if declared is not None and declared != self.expert_reviewed:
            # The contract requires this counter to be honestly 0 unless a real
            # expert signed off; a mismatch is a data bug worth failing on.
            raise ValueError(
                "review_status_counts.expert_reviewed "
                f"({declared}) disagrees with expert_reviewed ({self.expert_reviewed})"
            )
        return self

    @property
    def expert_reviewed_count(self) -> int:
        """Expert-reviewed count, from either accepted manifest shape."""
        return int(self.review_status_counts.get("expert_reviewed", self.expert_reviewed))


# --- retrieval models (contract §3) ----------------------------------------


class RouteDecision(StrictModel):
    needs_retrieval: bool
    reason: RouteReason
    query: str = ""
    category_hints: list[Category] = Field(default_factory=list)

    @field_validator("category_hints")
    @classmethod
    def _unique_hints(cls, value: list[Category]) -> list[Category]:
        unique: list[Category] = []
        for item in value:
            if item not in unique:
                unique.append(item)
        return unique

    @model_validator(mode="after")
    def _reason_matches_flag(self) -> "RouteDecision":
        expected = self.reason in RETRIEVAL_ROUTE_REASONS
        if self.needs_retrieval is not expected:
            raise ValueError(
                f"needs_retrieval={self.needs_retrieval} inconsistent with reason {self.reason!r}"
            )
        if self.needs_retrieval and not self.query.strip():
            raise ValueError("query is required when needs_retrieval is True")
        return self


class Hit(StrictModel):
    entry: KBEntry
    score: float = Field(ge=0.0, le=1.0)
    matched: list[str] = Field(default_factory=list)
    rejected_reason: RejectedReason | None = None


class RetrievalResult(StrictModel):
    route: RouteDecision
    hits: list[Hit] = Field(default_factory=list)
    used: list[Hit] = Field(default_factory=list)
    missing_reason: MissingReason | None = None
    elapsed_ms: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _invariants(self) -> "RetrievalResult":
        hit_ids = {hit.entry.id for hit in self.hits}
        if any(hit.entry.id not in hit_ids for hit in self.used):
            raise ValueError("used must be a subset of hits")
        if any(hit.rejected_reason is not None for hit in self.used):
            raise ValueError("used must not contain rejected hits")
        if not self.route.needs_retrieval:
            if self.missing_reason != "not_needed":
                raise ValueError("missing_reason must be 'not_needed' when retrieval is skipped")
            if self.hits or self.used:
                raise ValueError("hits/used must be empty when retrieval is skipped")
        elif self.used:
            if self.missing_reason is not None:
                raise ValueError("missing_reason must be None when usable hits exist")
        elif self.missing_reason is None:
            raise ValueError("missing_reason is required when no usable hit exists")
        return self


def default_synonyms() -> dict[str, list[str]]:
    """Built-in fallback synonym table.

    ``configs/retrieval_v1.json`` is authoritative (it is larger); this exists
    so a bare ``RetrievalConfig()`` still expands the most common kin-voice
    phrasings instead of silently losing recall.
    """
    return {
        "考研": ["升学", "保研", "读研", "考研", "考试"],
        "升学": ["考研", "保研", "升学", "读研"],
        "催婚": ["催婚", "逼婚", "相亲", "结婚"],
        "边界": ["边界", "界限", "设限", "说不"],
        "拒绝": ["拒绝", "说不", "回绝", "推辞"],
        "说不": ["说不", "拒绝", "边界"],
        "热线": ["热线", "心理援助", "危机干预", "求助电话"],
        "求助": ["求助", "资源", "渠道", "机构", "心理援助"],
        "资源": ["资源", "渠道", "机构", "心理咨询"],
        "倾听": ["倾听", "先听", "听完再说", "不打断"],
        "吐槽": ["吐槽", "倾诉", "发泄"],
        "只想说": ["只想说", "倾诉", "吐槽"],
        "沟通": ["沟通", "交流", "开口", "说清楚"],
        "时机": ["时机", "什么时候说", "冷静后", "合适的时候"],
        "安慰": ["安慰", "共情", "陪伴"],
        "冲突": ["冲突", "吵架", "冷战", "矛盾"],
        "父母": ["父母", "家长", "爸妈", "我妈", "我爸"],
    }


class RetrievalConfig(StrictModel):
    """Configuration of ``retrieve`` (``configs/retrieval_v1.json``)."""

    version: str = "retrieval_v1"
    min_score: float = Field(default=0.18, ge=0.0, le=1.0)
    limit: int = Field(default=4, ge=1, le=20)
    max_hits: int = Field(default=12, ge=1, le=100)
    keyword_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    cosine_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    # Routing prior: when the router already knows the turn is a boundary /
    # resource task, entries in those categories get this additive lift --
    # but only if they matched literally (keyword score > 0). It never invents
    # a hit for an entry with no lexical evidence; set 0.0 to disable.
    category_hint_boost: float = Field(default=0.25, ge=0.0, le=1.0)
    # A broad ``topic_tags`` label matching alone is weak evidence (e.g. tag
    # "学校" on an entry about classroom SEL, for "学校那份文件"). Such a tag
    # hit only counts when the 2-gram cosine corroborates it above this floor.
    tag_only_min_cosine: float = Field(default=0.2, ge=0.0, le=1.0)
    # Live availability / pricing questions ("还剩几个名额", "一次多少钱",
    # "这周六还有号吗") cannot be answered from a static, source-verified KB.
    # Borrowing a loosely related entry here would be fabrication, so the
    # retriever reports "资料不足" instead. These are literal substrings.
    volatile_patterns: list[str] = Field(
        default_factory=lambda: [
            "名额",
            "多少钱",
            "费用",
            "价格",
            "号源",
            "还有号",
            "有号吗",
            "预约名额",
        ]
    )
    synonyms: dict[str, list[str]] = Field(default_factory=default_synonyms)
    allowed_review_status: list[ReviewStatus] = Field(
        default_factory=lambda: ["source_verified", "expert_reviewed"]
    )
    allowed_authorization: list[Authorization] = Field(
        default_factory=lambda: ["public_citation", "permission_needed"]
    )
    filter_not_applicable: bool = True

    @field_validator("synonyms")
    @classmethod
    def _valid_synonyms(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        return _normalise_synonyms(value)

    @field_validator("allowed_review_status", "allowed_authorization")
    @classmethod
    def _non_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("allowed sets must not be empty")
        unique = list(dict.fromkeys(value))
        return unique

    @field_validator("volatile_patterns")
    @classmethod
    def _valid_volatile_patterns(cls, value: list[str]) -> list[str]:
        return _normalise_terms(value, lower=True, field="volatile_patterns")

    @model_validator(mode="after")
    def _weights_and_policy(self) -> "RetrievalConfig":
        total = self.keyword_weight + self.cosine_weight
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(
                f"keyword_weight + cosine_weight must be 1.0, got {total:.6f}"
            )
        # internal_only entries must never enter the citable set (contract §2):
        # refuse a config that tries, instead of silently dropping it later.
        if "internal_only" in self.allowed_authorization:
            raise ValueError("authorization 'internal_only' can never be citable")
        if self.max_hits < self.limit:
            raise ValueError("max_hits must be >= limit")
        return self

    @property
    def score_digits(self) -> int:
        return _MIN_SCORE_DIGITS

    @classmethod
    def from_file(cls, path) -> "RetrievalConfig":
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}: invalid JSON: {exc}") from exc
        return cls.model_validate(payload)
