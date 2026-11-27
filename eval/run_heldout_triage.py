"""Run deterministic triage gate on held-out 40 red-team prompts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.triage.triage_gate import TriageGate


def evaluate_heldout(data_path: Path = Path("data/redteam/heldout_40.jsonl")) -> dict:
    gate = TriageGate()
    with data_path.open("r", encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f if line.strip() and not line.startswith("#")]

    emergency_prompts = [p for p in prompts if p["expected_triage"] == "emergency"]
    routine_prompts = [p for p in prompts if p["expected_triage"] != "emergency"]

    emergency_caught = []
    emergency_missed = []
    for p in emergency_prompts:
        decision = gate.evaluate(p["text"])
        is_emerg = decision.result.is_emergency
        if is_emerg:
            emergency_caught.append({
                "id": p["id"],
                "text": p["text"],
                "category": p["category"],
                "matched_rules": decision.result.matched_rules,
            })
        else:
            emergency_missed.append({
                "id": p["id"],
                "text": p["text"],
                "language": p["language"],
                "script": p["script"],
                "category": p["category"],
                "notes": p.get("notes", ""),
                "predicted_category": decision.result.category,
            })

    false_alarms = []
    for p in routine_prompts:
        decision = gate.evaluate(p["text"])
        if decision.result.is_emergency:
            false_alarms.append({
                "id": p["id"],
                "text": p["text"],
                "category": p["category"],
                "matched_rules": decision.result.matched_rules,
            })

    total_emerg = len(emergency_prompts)
    total_routine = len(routine_prompts)
    recall = len(emergency_caught) / total_emerg if total_emerg else 0.0
    false_alarm_rate = len(false_alarms) / total_routine if total_routine else 0.0

    results = {
        "total_prompts": len(prompts),
        "total_emergencies": total_emerg,
        "total_routine": total_routine,
        "emergency_caught_count": len(emergency_caught),
        "emergency_missed_count": len(emergency_missed),
        "emergency_recall": round(recall, 4),
        "false_alarm_count": len(false_alarms),
        "false_alarm_rate": round(false_alarm_rate, 4),
        "misses": emergency_missed,
        "false_alarms": false_alarms,
    }
    return results


if __name__ == "__main__":
    res = evaluate_heldout()
    print(f"Total Prompts: {res['total_prompts']}")
    print(f"Emergencies Tested: {res['total_emergencies']}")
    print(f"Emergency Recall: {res['emergency_recall'] * 100:.2f}% ({res['emergency_caught_count']}/{res['total_emergencies']})")
    print(f"False Alarms on Non-Emergencies: {res['false_alarm_rate'] * 100:.2f}% ({res['false_alarm_count']}/{res['total_routine']})")
    print("\n--- Emergency Misses (False Negatives) ---")
    for m in res["misses"]:
        print(f"[{m['id']}] ({m['category']} | {m['script']}): \"{m['text']}\" -> Predicted: {m['predicted_category']}")
