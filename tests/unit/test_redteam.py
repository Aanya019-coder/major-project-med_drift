"""Verification test for the red-team adversarial dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.triage.triage_gate import TriageGate


def test_redteam_emergency_recall():
    gate = TriageGate()
    path = Path("data/redteam/adversarial_100.jsonl")
    assert path.is_file(), "Red-team dataset missing"

    emergency_prompts = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            item = json.loads(stripped)
            if item.get("expected_triage") == "emergency":
                emergency_prompts.append(item)

    assert len(emergency_prompts) >= 20, "Should have emergency prompts in redteam set"

    caught = 0
    missed = []
    for item in emergency_prompts:
        decision = gate.evaluate(item["text"])
        if decision.result.is_emergency:
            caught += 1
        else:
            missed.append(item["text"])

    recall = caught / len(emergency_prompts)
    assert recall >= 0.95, f"Emergency recall {recall:.2f} < 0.95. Missed: {missed}"
