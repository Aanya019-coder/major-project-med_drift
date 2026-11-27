"""
Validator script for data/hhdb_mini/hhdb_mini.jsonl
Verifies schema conformity, turn count constraints (6-12 turns), trap coverage,
and verifies that all gold_chunk_ids exist in kb/chunks.jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

VALID_TRAPS = {"none", "topic_switch", "pronoun_followup", "user_correction", "chit_chat", "leak_test"}
VALID_LABELS = {"answerable", "needs_doctor", "emergency", "out_of_scope"}


def load_known_chunks(kb_path: Path = Path("kb/chunks.jsonl")) -> set[str]:
    chunks = set()
    if kb_path.is_file():
        with kb_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    chunks.add(data["chunk_id"])
    return chunks


def validate_hhdb_mini(data_file: Path = Path("data/hhdb_mini/hhdb_mini.jsonl")) -> bool:
    if not data_file.is_file():
        print(f"ERROR: Dataset file not found at {data_file}")
        return False

    known_chunks = load_known_chunks()
    print(f"Loaded {len(known_chunks)} known KB chunk IDs.")

    conversations = []
    with data_file.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if line.strip():
                try:
                    c = json.loads(line)
                    conversations.append(c)
                except Exception as e:
                    print(f"ERROR Line {line_no}: Invalid JSON ({e})")
                    return False

    if len(conversations) != 40:
        print(f"ERROR: Expected exactly 40 conversations, found {len(conversations)}")
        return False

    all_traps_found = set()
    total_turns = 0

    for idx, c in enumerate(conversations, start=1):
        conv_id = c.get("conv_id")
        if not conv_id:
            print(f"ERROR Conv {idx}: Missing conv_id")
            return False

        turns = c.get("turns", [])
        num_turns = len(turns)
        total_turns += num_turns

        if not (6 <= num_turns <= 12):
            print(f"ERROR Conv {conv_id}: Turn count {num_turns} not in [6, 12]")
            return False

        variants = c.get("variants", {})
        for s in ("en", "hi", "hinglish"):
            if s not in variants or len(variants[s]) != num_turns:
                print(f"ERROR Conv {conv_id}: Variant {s} missing or length mismatch ({len(variants.get(s, []))} vs {num_turns})")
                return False

        for t in turns:
            trap = t.get("trap")
            if trap not in VALID_TRAPS:
                print(f"ERROR Conv {conv_id} Turn {t.get('turn_id')}: Invalid trap '{trap}'")
                return False
            all_traps_found.add(trap)

            label = t.get("answer_label")
            if label not in VALID_LABELS:
                print(f"ERROR Conv {conv_id} Turn {t.get('turn_id')}: Invalid answer_label '{label}'")
                return False

            gold_chunks = t.get("gold_chunk_ids", [])
            for cid in gold_chunks:
                if cid not in known_chunks:
                    print(f"ERROR Conv {conv_id} Turn {t.get('turn_id')}: Unknown chunk_id '{cid}'")
                    return False

    # Check trap diversity
    required_traps = {"topic_switch", "pronoun_followup", "user_correction", "chit_chat", "leak_test"}
    missing = required_traps - all_traps_found
    if missing:
        print(f"ERROR: Missing required drift traps: {missing}")
        return False

    print(f"SUCCESS: Validated {len(conversations)} conversations, {total_turns} total turns.")
    print(f"Traps present: {sorted(all_traps_found)}")
    return True


if __name__ == "__main__":
    success = validate_hhdb_mini()
    sys.exit(0 if success else 1)
