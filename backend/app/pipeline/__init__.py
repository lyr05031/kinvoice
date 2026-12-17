"""RAG + multi-role pipeline (state v2, policy v2, three roles, offline provider).

Import from the submodules; this package only re-exports the public contract names.
"""
from .config import PipelineConfig, load_pipeline_config
from .orchestrator import Orchestrator
from .schemas import (
    BudgetState, CitationCheck, Correction, PipelineTurnResponse, PolicyDecisionV2,
    RetrievalTrace, Retraction, RoleRecord, SourceCard, SupportState,
)

__all__ = [
    "BudgetState", "CitationCheck", "Correction", "Orchestrator", "PipelineConfig",
    "PipelineTurnResponse", "PolicyDecisionV2", "RetrievalTrace", "Retraction",
    "RoleRecord", "SourceCard", "SupportState", "load_pipeline_config",
]
