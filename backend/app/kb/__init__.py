"""KinVoice knowledge-base retrieval layer (contract §3).

Public interface used by the pipeline::

    from app.kb import load_kb, retrieve, KnowledgeBase, RetrievalResult

Everything here is deterministic and offline: 0 model calls, 0 network calls.

Modules:
    schema    -- strict pydantic models (KBEntry, Hit, RetrievalResult, ...)
    loader    -- JSONL loading with loud line-numbered errors, KnowledgeBase
    router    -- route_turn: is this turn ordinary venting or a real request?
    retriever -- retrieve: keyword + 2-gram TF-IDF hybrid search with filters
"""

from .loader import (
    KBLoadError,
    KnowledgeBase,
    load_config,
    load_kb,
    load_manifest,
)
from .retriever import retrieve
from .router import route_turn
from .schema import (
    Hit,
    KBEntry,
    KBManifest,
    KBSource,
    ManifestSource,
    RetrievalConfig,
    RetrievalResult,
    RouteDecision,
    StrictModel,
)

__version__ = "retrieval-1.0"

__all__ = [
    "__version__",
    # schema
    "StrictModel",
    "KBSource",
    "KBEntry",
    "KBManifest",
    "ManifestSource",
    "Hit",
    "RetrievalResult",
    "RouteDecision",
    "RetrievalConfig",
    # loading
    "KnowledgeBase",
    "KBLoadError",
    "load_kb",
    "load_manifest",
    "load_config",
    # routing / retrieval
    "route_turn",
    "retrieve",
]
