"""Triage gate module for MedDriftGuard.

Deterministic red-flag detection + classifier interface for emergency/urgent/routine/non-medical
classification. Runs on EVERY turn before the retriever or generator.
"""

from src.triage.triage_gate import TriageGate, TriageDecision

__all__ = ["TriageGate", "TriageDecision"]
