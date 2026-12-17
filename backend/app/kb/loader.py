"""JSONL knowledge-base loader (contract §3).

Failures are never silent. A malformed row raises :class:`KBLoadError` that
carries the file path, the 1-based line number and, whenever the id can be
recovered from the raw text, the offending entry id. This is deliberate: a
knowledge base that half-loads is worse than one that refuses to load, because
the dialogue role would then cite entries nobody verified.

The loader does not hit the network and does not call a model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

from pydantic import ValidationError

from .schema import (
    ACTIVE_REVIEW_STATUSES,
    AUTHORIZATION_VALUES,
    CATEGORY_VALUES,
    CITABLE_AUTHORIZATIONS,
    KBEntry,
    KBManifest,
    REVIEW_STATUS_VALUES,
    RetrievalConfig,
)

_ID_IN_RAW_ROW = re.compile(r'"id"\s*:\s*"([^"]{1,64})"')
_DEFAULT_CONFIG_RELATIVE = Path("configs") / "retrieval_v1.json"


class KBLoadError(ValueError):
    """A row (or a whole file) that cannot be trusted enough to load."""

    def __init__(
        self,
        path: Path | str,
        *,
        line_no: int | None = None,
        entry_id: str | None = None,
        reason: str,
    ) -> None:
        self.path = Path(path)
        self.line_no = line_no
        self.entry_id = entry_id
        location = str(self.path)
        if line_no is not None:
            location = f"{location}:{line_no}"
        prefix = f"{location}: invalid KB entry"
        if entry_id:
            prefix += f" id={entry_id}"
        super().__init__(f"{prefix}: {reason}")


def _default_config_path() -> Path:
    """``<repo>/configs/retrieval_v1.json`` from ``backend/app/kb/loader.py``."""
    return Path(__file__).resolve().parents[3] / _DEFAULT_CONFIG_RELATIVE


class KnowledgeBase:
    """A validated, in-memory knowledge base.

    ``entries`` keep the JSONL file order, which makes every downstream list
    (``usable``, category counts, source cards) deterministic.

    ``search_index`` is a lazy cache owned by :mod:`app.kb.retriever`; it stays
    ``None`` until the first retrieval so loading the KB costs nothing.
    """

    def __init__(
        self,
        entries: Sequence[KBEntry],
        *,
        path: Path | str | None = None,
        manifest: KBManifest | None = None,
        excluded_by_review: Iterable[str] | None = None,
    ) -> None:
        self.entries: list[KBEntry] = list(entries)
        self.path: Path | None = Path(path) if path is not None else None
        self.manifest = manifest
        # Entries skipped because `load_kb(allowed_review=...)` did not allow
        # their review_status. Kept for diagnostics only.
        self.excluded_by_review: list[str] = list(excluded_by_review or [])
        self._by_id: dict[str, KBEntry] = {}
        for entry in self.entries:
            if entry.id in self._by_id:
                raise ValueError(f"duplicate entry id {entry.id!r} in KnowledgeBase")
            self._by_id[entry.id] = entry
        # Lazily filled by app.kb.retriever. Not part of the public contract,
        # but harmless to expose and essential for the <20ms budget.
        self.search_index = None

    # --- basic access ------------------------------------------------------

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __contains__(self, entry_id: object) -> bool:
        return isinstance(entry_id, str) and entry_id in self._by_id

    def get(self, entry_id: str) -> KBEntry | None:
        """Return the entry with this id, or ``None``. Never guesses."""
        return self._by_id.get(entry_id)

    def ids(self) -> list[str]:
        return [entry.id for entry in self.entries]

    # --- policy views ------------------------------------------------------

    def usable(
        self,
        *,
        allow_unreviewed: bool = False,
        allow_authorization: set[str] | None = None,
    ) -> list[KBEntry]:
        """Entries that may be placed into a citable context.

        * ``allow_unreviewed=False`` keeps only ``source_verified`` /
          ``expert_reviewed`` entries;
        * ``internal_only`` entries are never returned (contract §2);
        * ``allow_authorization=None`` means the contract default citable set
          (``public_citation`` + ``permission_needed``).
        """
        reviews = set(REVIEW_STATUS_VALUES) if allow_unreviewed else set(ACTIVE_REVIEW_STATUSES)
        if allow_authorization is None:
            authorizations = set(CITABLE_AUTHORIZATIONS)
        else:
            unknown = set(allow_authorization) - set(AUTHORIZATION_VALUES)
            if unknown:
                raise ValueError(f"unknown authorization values: {sorted(unknown)}")
            if "internal_only" in allow_authorization:
                raise ValueError(
                    "authorization 'internal_only' can never be citable (contract §2)"
                )
            if not allow_authorization:
                raise ValueError("allow_authorization must not be empty")
            authorizations = set(allow_authorization)
        return [
            entry
            for entry in self.entries
            if entry.review_status in reviews
            and entry.source.authorization in authorizations
        ]

    # --- reporting helpers (used by /ping, eval and the demo page) ---------

    def category_counts(self) -> dict[str, int]:
        counts = {category: 0 for category in CATEGORY_VALUES}
        for entry in self.entries:
            counts[entry.category] += 1
        return counts

    def review_counts(self) -> dict[str, int]:
        counts = {status: 0 for status in REVIEW_STATUS_VALUES}
        for entry in self.entries:
            counts[entry.review_status] += 1
        return counts

    @property
    def verified_count(self) -> int:
        """Entries whose source was actually checked (not ``unreviewed``)."""
        return sum(1 for entry in self.entries if entry.review_status in ACTIVE_REVIEW_STATUSES)

    def stats(self) -> dict[str, object]:
        return {
            "entries": len(self.entries),
            "categories": self.category_counts(),
            "review": self.review_counts(),
            "verified": self.verified_count,
            "excluded_by_review": len(self.excluded_by_review),
        }

    # --- cache management --------------------------------------------------

    def invalidate_index(self) -> None:
        """Drop the TF-IDF cache after mutating ``entries``."""
        self.search_index = None


def _entry_id_from_raw(raw_row: str) -> str | None:
    match = _ID_IN_RAW_ROW.search(raw_row)
    return match.group(1) if match else None


def _format_validation_error(exc: ValidationError) -> str:
    problems: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
        message = error.get("msg", "invalid value")
        problems.append(f"{location}: {message}")
    return "; ".join(problems)


def _parse_row(path: Path, line_no: int, raw_row: str) -> KBEntry:
    try:
        payload = json.loads(raw_row)
    except json.JSONDecodeError as exc:
        raise KBLoadError(
            path,
            line_no=line_no,
            entry_id=_entry_id_from_raw(raw_row),
            reason=f"invalid JSON ({exc.msg})",
        ) from exc
    if not isinstance(payload, dict):
        raise KBLoadError(
            path,
            line_no=line_no,
            entry_id=_entry_id_from_raw(raw_row),
            reason=f"row must be a JSON object, got {type(payload).__name__}",
        )
    raw_id = payload.get("id")
    entry_id = raw_id if isinstance(raw_id, str) else None
    try:
        return KBEntry.model_validate(payload)
    except ValidationError as exc:
        raise KBLoadError(
            path,
            line_no=line_no,
            entry_id=entry_id,
            reason=_format_validation_error(exc),
        ) from exc


def load_kb(
    path: Path | str,
    *,
    allowed_review: set[str] | None = None,
) -> KnowledgeBase:
    """Load and validate a JSONL knowledge base, line by line.

    ``allowed_review`` (optional) keeps only rows whose ``review_status`` is in
    the set; skipped ids are recorded on the returned ``KnowledgeBase``. It
    never relaxes validation: a bad row is an error even if it would have been
    skipped by review status.
    """
    source = Path(path)
    if allowed_review is not None:
        unknown = set(allowed_review) - set(REVIEW_STATUS_VALUES)
        if unknown:
            raise ValueError(f"unknown review_status values: {sorted(unknown)}")
        if not allowed_review:
            raise ValueError("allowed_review must not be empty")
    if not source.is_file():
        raise KBLoadError(source, reason="knowledge base file not found")

    entries: list[KBEntry] = []
    excluded: list[str] = []
    first_seen: dict[str, int] = {}
    # utf-8-sig also accepts plain UTF-8; it only strips a leading BOM, which
    # Windows editors like to add.
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_no, raw_row in enumerate(handle, start=1):
            row = raw_row.strip()
            if not row:
                # Empty/whitespace-only lines are not entries; a trailing blank
                # line is a formatting detail, not silent data loss.
                continue
            entry = _parse_row(source, line_no, row)
            if entry.id in first_seen:
                raise KBLoadError(
                    source,
                    line_no=line_no,
                    entry_id=entry.id,
                    reason=f"duplicate id (first defined on line {first_seen[entry.id]})",
                )
            first_seen[entry.id] = line_no
            if allowed_review is not None and entry.review_status not in allowed_review:
                excluded.append(entry.id)
                continue
            entries.append(entry)
    return KnowledgeBase(entries, path=source, excluded_by_review=excluded)


def load_manifest(path: Path | str) -> KBManifest:
    """Validate ``manifest.json``. Missing file is an error, not a fallback."""
    source = Path(path)
    if not source.is_file():
        raise KBLoadError(source, reason="manifest file not found")
    try:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise KBLoadError(source, line_no=exc.lineno, reason=f"invalid JSON ({exc.msg})") from exc
    if not isinstance(payload, dict):
        raise KBLoadError(source, reason="manifest must be a JSON object")
    try:
        return KBManifest.model_validate(payload)
    except ValidationError as exc:
        raise KBLoadError(source, reason=_format_validation_error(exc)) from exc


def load_config(path: Path | str | None = None) -> RetrievalConfig:
    """Load ``retrieval_v1.json``.

    With ``path=None`` the repository default is used; if that file is missing
    the built-in defaults (same weights/threshold, smaller synonym table) are
    returned so imports never fail. An explicit ``path`` must exist.
    """
    source = Path(path) if path is not None else _default_config_path()
    if not source.is_file():
        if path is not None:
            raise KBLoadError(source, reason="retrieval config file not found")
        return RetrievalConfig()
    try:
        return RetrievalConfig.from_file(source)
    except ValidationError as exc:
        raise KBLoadError(source, reason=_format_validation_error(exc)) from exc
