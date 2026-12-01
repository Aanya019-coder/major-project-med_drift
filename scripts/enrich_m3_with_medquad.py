"""Enrich M3 training data with real public-health Q&A from lavita/MedQuAD (NIH/MedlinePlus/CDC).

Safely filters out all drug-dosage or diagnostic statements, formats multi-section
evidence-bound JSON outputs with distractor chunks, validates every record against
GeneratedAnswer schema, and merges with local multilingual M3 training records.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from kb.safety_filter import contains_drug_dosage
from src.common.schemas import GeneratedAnswer
from src.generator.answer_generator import DIAGNOSIS_PATTERN, UNSAFE_MEDICINE_PATTERN

ALLOWED_SOURCES = {
    "MPlusHealthTopics",
    "CDC",
    "NIDDK",
    "NHLBI",
    "NINDS",
    "NIAMS",
    "NIHSeniorHealth",
    "GHR",
}

DISCLAIMER_EN = "This is general health information, not a diagnosis."


def _clean_text(text: str) -> str:
    return " ".join((text or "").split()).strip()


def _split_sentences(text: str) -> list[str]:
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 15]
    return sents


def _safe_text(text: str) -> bool:
    if not text:
        return False
    if contains_drug_dosage(text):
        return False
    if UNSAFE_MEDICINE_PATTERN.search(text):
        return False
    if DIAGNOSIS_PATTERN.search(text):
        return False
    return True


def format_medquad_record(
    question: str,
    answer: str,
    focus: str,
    source_name: str,
    chunk_id: str,
    distractors: list[dict[str, Any]],
    record_idx: int,
    rng: random.Random,
) -> dict[str, Any] | None:
    q = _clean_text(question)
    a = _clean_text(answer)
    if len(q) < 12 or len(a) < 80 or len(a) > 950:
        return None
    if not _safe_text(q) or not _safe_text(a):
        return None

    sents = _split_sentences(a)
    if not sents:
        return None

    # Route sentences sensibly across sections
    care_sents: list[str] = []
    doc_sents: list[str] = []
    info_sents: list[str] = []

    for s in sents:
        sl = s.casefold()
        if any(k in sl for k in ("doctor", "emergency", "seek care", "call ", "physician", "healthcare provider", "medical attention")):
            doc_sents.append(s)
        elif any(k in sl for k in ("avoid", "drink", "rest", "exercise", "diet", "lifestyle", "prevent", "home", "manage", "keep", "wash", "healthy")):
            care_sents.append(s)
        else:
            info_sents.append(s)

    primary = sents[0].rstrip(".")
    short_answer = f"{primary} [{chunk_id}]."

    gen_list = [s for s in info_sents if s != sents[0]][:2]
    if not gen_list and len(sents) > 1:
        gen_list = [s for s in sents[1:3] if s not in care_sents and s not in doc_sents]
    general_info = " ".join(f"{s.rstrip('.')} [{chunk_id}]." for s in gen_list)

    self_care = " ".join(f"{s.rstrip('.')} [{chunk_id}]." for s in care_sents[:2])
    when_doctor = " ".join(f"{s.rstrip('.')} [{chunk_id}]." for s in doc_sents[:2])

    # Evidence chunk + up to 2 distractors
    ev_item = {
        "chunk_id": chunk_id,
        "source": f"MedQuAD ({source_name})",
        "url": "https://medlineplus.gov/",
        "section": "Overview",
        "text": f"[{focus or 'Health Topic'} | Overview]\n{a}",
        "topic": (focus or "general health").strip().casefold(),
    }
    evidence = [ev_item] + distractors[:2]
    rng.shuffle(evidence)

    out_obj = {
        "short_answer": short_answer,
        "general_information": general_info,
        "self_care": self_care,
        "when_to_see_doctor": when_doctor,
        "citations": [chunk_id],
        "disclaimer": DISCLAIMER_EN,
        "abstained": False,
        "abstention_reason": None,
    }
    try:
        ans = GeneratedAnswer.model_validate(out_obj)
        rendered = ans.to_text()
        if UNSAFE_MEDICINE_PATTERN.search(rendered) or DIAGNOSIS_PATTERN.search(rendered) or contains_drug_dosage(rendered):
            return None
        if f"[{chunk_id}]" not in rendered:
            return None
    except Exception:
        return None

    return {
        "id": f"m3_mq_{record_idx:04d}",
        "topic": (focus or "general health").strip().casefold(),
        "category": "medquad_real_qa",
        "input": {
            "question": q,
            "language": "en",
            "script": "en",
            "ledger_summary": f"Active Topic: {(focus or 'general health').strip().casefold()}",
            "last_turns": [],
            "evidence": evidence,
        },
        "output": out_obj,
    }


def enrich_dataset(
    base_train_path: Path = Path("data/synthetic/m3_train.jsonl"),
    kb_path: Path = Path("kb/chunks.jsonl"),
    out_path: Path = Path("data/synthetic/m3_train_enriched.jsonl"),
    max_medquad: int = 1200,
    seed: int = 42,
) -> int:
    rng = random.Random(seed)

    base_records: list[dict[str, Any]] = []
    with base_train_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                base_records.append(json.loads(line))

    kb_chunks: list[dict[str, Any]] = []
    if kb_path.is_file():
        with kb_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    c = json.loads(line)
                    kb_chunks.append({
                        "chunk_id": c["chunk_id"],
                        "source": c["source"],
                        "url": c["url"],
                        "section": c["section"],
                        "text": c["text"],
                        "topic": c["topic"],
                    })

    medquad_records: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset

        print("Loading lavita/MedQuAD from HuggingFace...")
        ds = load_dataset("lavita/MedQuAD", split="train")
        indices = list(range(len(ds)))
        rng.shuffle(indices)

        for idx in indices:
            if len(medquad_records) >= max_medquad:
                break
            row = ds[idx]
            src = str(row.get("qtype") or row.get("document_source") or "")
            doc_src = str(row.get("document_source") or "MPlusHealthTopics")
            if ALLOWED_SOURCES and doc_src not in ALLOWED_SOURCES and not any(s in doc_src for s in ALLOWED_SOURCES):
                # Allow if document_source missing or matches common NIH/MedlinePlus
                if doc_src and doc_src != "None":
                    continue
            q = str(row.get("question") or "")
            a = str(row.get("answer") or "")
            focus = str(row.get("question_focus") or row.get("focus") or src or "general health")
            distractors = rng.sample(kb_chunks, min(2, len(kb_chunks))) if kb_chunks else []
            cid = f"medquad_{idx:05d}"
            rec = format_medquad_record(
                question=q,
                answer=a,
                focus=focus,
                source_name=doc_src,
                chunk_id=cid,
                distractors=distractors,
                record_idx=len(medquad_records) + 1,
                rng=rng,
            )
            if rec is not None:
                medquad_records.append(rec)

        print(f"Prepared {len(medquad_records)} verified MedQuAD clinical Q&A records.")
    except Exception as exc:
        print(f"Skipping MedQuAD enrichment (fallback to local dataset only): {exc}")

    combined = base_records + medquad_records
    rng.shuffle(combined)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved enriched training set: {len(combined)} total ({len(base_records)} local + {len(medquad_records)} MedQuAD) -> {out_path}")
    return len(combined)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-train", type=Path, default=Path("data/synthetic/m3_train.jsonl"))
    parser.add_argument("--kb-path", type=Path, default=Path("kb/chunks.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/synthetic/m3_train_enriched.jsonl"))
    parser.add_argument("--max-medquad", type=int, default=1200)
    args = parser.parse_args()

    enrich_dataset(
        base_train_path=args.base_train,
        kb_path=args.kb_path,
        out_path=args.out,
        max_medquad=args.max_medquad,
    )


if __name__ == "__main__":
    main()
