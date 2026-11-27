"""End-to-end MedDriftGuard orchestration pipeline.

Ties together: Triage → Rewriter → Ledger → Retriever → Generator → Verifier
in the correct order, with PipelineTrace recording every stage.
"""

from src.pipeline.orchestrator import MedDriftGuardPipeline

__all__ = ["MedDriftGuardPipeline"]
