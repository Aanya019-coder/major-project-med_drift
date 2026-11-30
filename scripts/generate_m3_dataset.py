"""Generate high-quality conversational training and validation pairs for MedDriftGuard M3 (Generator).

Creates training records adhering to GENERATOR_SYSTEM_PROMPT and GeneratedAnswer schema:
- Question & clinical intent
- Retrieved evidence chunks
- Active ledger summary
- Multi-section assistant JSON (short_answer, general_information, self_care, when_to_see_doctor, citations, disclaimer)
Strictly enforces zero-dosing (no mg/ml), zero-diagnosis, and verified citations.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from src.generator.prompt_templates import GENERATOR_SYSTEM_PROMPT
from kb.safety_filter import contains_drug_dosage

KB_PATH = Path("kb/chunks.jsonl")
OUT_TRAIN = Path("data/synthetic/m3_train.jsonl")
OUT_VAL = Path("data/synthetic/m3_val.jsonl")
OUT_MANIFEST = Path("data/synthetic/m3_manifest.json")


# Realistic user query templates mapped to topics
QUERY_TEMPLATES = {
    "common cold": [
        "What causes a common cold and how long does it last?",
        "I have a runny nose and scratchy throat, what can help at home?",
        "How to relieve congestion from cold?",
        "When should someone see a doctor for a bad cold?",
    ],
    "influenza flu": [
        "How do I know if I have the flu or just a cold?",
        "What are the best home self-care measures for flu fever and aches?",
        "What are emergency warning signs of flu complications?",
        "How can I prevent spreading the flu to my family?",
    ],
    "sore throat": [
        "My throat is scratchy and hurts when swallowing. What causes this?",
        "What home remedies can soothe an irritated throat?",
        "Can saltwater gargling help throat pain?",
        "When does a sore throat require a doctor visit?",
    ],
    "allergies": [
        "Why do I sneeze so much during seasonal changes?",
        "What triggers allergic rhinitis and how can I avoid it?",
        "How to relieve itchy watery eyes and runny nose naturally?",
    ],
    "bronchitis": [
        "I have a deep chest cough with mucus after a cold. Is it bronchitis?",
        "How long does acute bronchitis cough take to heal?",
        "What home care helps soothe bronchial chest congestion?",
        "When should I be concerned about a persistent bronchitis cough?",
    ],
    "asthma": [
        "What is asthma and what happens inside the airways?",
        "What common triggers provoke an asthma flare-up?",
        "What are critical red flags for an asthma emergency?",
    ],
    "diabetes": [
        "What are the early warning signs and symptoms of type 2 diabetes?",
        "What diet and foods should I eat to manage blood sugar?",
        "What lifestyle habits improve insulin sensitivity?",
        "What medical monitoring is essential for diabetes patients?",
    ],
    "cholesterol": [
        "What is the difference between LDL and HDL cholesterol?",
        "What dietary changes lower bad cholesterol naturally?",
        "How does aerobic exercise improve lipid profiles?",
    ],
    "stomach pain": [
        "What are the most common non-emergency causes of a stomach ache?",
        "What foods or fluids are safe to consume with mild stomach pain?",
        "When is abdominal pain an emergency requiring hospital care?",
    ],
    "nausea vomiting": [
        "What helps settle an upset stomach and nausea?",
        "How should I rehydrate after vomiting?",
        "What bland foods should I eat after an upset stomach?",
    ],
    "constipation": [
        "What causes constipation and how to relieve it naturally?",
        "How much dietary fiber and water is needed for regular digestion?",
        "When does constipation indicate a more serious medical issue?",
    ],
    "food poisoning": [
        "What are the main symptoms of food poisoning?",
        "How to recover from food poisoning at home and prevent dehydration?",
        "When is medical evaluation necessary for foodborne illness?",
    ],
    "back pain": [
        "What causes sudden acute lower back pain after lifting?",
        "Should I use ice or heat for back pain?",
        "Is strict bed rest recommended for a strained back?",
        "What are the warning signs of nerve compression in back pain?",
    ],
    "neck pain": [
        "How can I relieve neck stiffness from computer posture?",
        "What gentle stretches help cervical neck strain?",
    ],
    "migraine": [
        "What are the symptoms of a migraine and sensory aura?",
        "What should I do when a migraine attack starts?",
        "How can I identify and avoid migraine triggers?",
    ],
    "arthritis joint pain": [
        "What is osteoarthritis and how does it affect joints?",
        "What low-impact exercises are best for joint stiffness?",
        "How does maintaining healthy weight protect knees and hips?",
    ],
    "burns": [
        "What is the immediate first aid for a hot water burn?",
        "Should I put ice or butter on a fresh burn?",
        "When does a burn require immediate emergency medical care?",
    ],
    "wound care cuts": [
        "How should I clean and bandage a minor scrape or cut?",
        "What signs indicate that a cut has become infected?",
    ],
    "insect bites": [
        "How to reduce swelling and itching from a mosquito bite or sting?",
        "What are the signs of a severe allergic reaction to an insect sting?",
    ],
    "eczema skin rash": [
        "What is eczema and how should I moisturize irritated skin?",
        "What triggers atopic dermatitis flare-ups?",
        "What bathing habits protect the skin moisture barrier?",
    ],
    "hives urticaria": [
        "What causes sudden itchy hives on the skin?",
        "How can I soothe itchy hives at home?",
        "When are hives a sign of a life-threatening allergic reaction?",
    ],
    "acne": [
        "What causes facial acne breakouts and how should I wash my skin?",
        "Why is popping or squeezing pimples harmful?",
    ],
    "insomnia sleep": [
        "What are the core rules of good sleep hygiene for insomnia?",
        "Why should I avoid screens and caffeine before bed?",
    ],
    "anxiety stress": [
        "What physical symptoms does stress and anxiety cause?",
        "What deep breathing or relaxation techniques help calm anxiety?",
        "Where can I access mental health tele-counseling support?",
    ],
    "eye strain": [
        "What is digital eye strain and what is the 20-20-20 rule?",
        "How can I prevent dry burning eyes when working on screens?",
    ],
    "toothache oral health": [
        "What temporary home remedies relieve a toothache before seeing a dentist?",
        "When does a toothache require emergency dental care?",
    ],
    "nutrition vitamins": [
        "What foods provide essential iron and prevent anemia?",
        "How does morning sunlight assist vitamin D synthesis?",
    ],
    "heat exhaustion dehydration": [
        "What is the difference between heat exhaustion and heat stroke?",
        "How should someone hydrate and cool down in extreme heat?",
    ],
    "fever": [
        "What body temperature is considered a fever?",
        "What are the best home comfort measures for a fever?",
        "When should a fever in adults or children be evaluated by a doctor?",
    ],
    "cough": [
        "What is the difference between a productive and dry cough?",
        "What home fluids help thin mucus in a cough?",
        "When does a persistent cough require medical attention?",
    ],
    "acidity and gerd": [
        "What is acid reflux and GERD?",
        "What dietary habits reduce nighttime heartburn?",
        "Should I lie down immediately after eating a meal?",
    ],
    "diarrhoea and dehydration": [
        "What is the most critical risk from acute diarrhea?",
        "How does oral rehydration solution (ORS) prevent dehydration?",
    ],
}


def build_m3_records() -> list[dict]:
    # Load chunks
    chunks_by_topic: dict[str, list[dict]] = {}
    with KB_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            topic = c.get("topic", "").strip().casefold()
            chunks_by_topic.setdefault(topic, []).append(c)

    records = []

    for topic, queries in QUERY_TEMPLATES.items():
        # Find matching chunks
        matching_chunks = chunks_by_topic.get(topic, [])
        if not matching_chunks:
            # Fuzzy match topic
            for t_key, t_chunks in chunks_by_topic.items():
                if topic in t_key or t_key in topic:
                    matching_chunks = t_chunks
                    break

        if not matching_chunks:
            continue

        for q in queries:
            q_words = {w.casefold() for w in re.findall(r"\b[a-zA-Z]{3,}\b", q)}

            # Organize sentences
            care_sents = []
            doc_sents = []
            overview_sents = []
            all_sents = []

            for chunk in matching_chunks:
                cid = chunk["chunk_id"]
                sec = chunk.get("section", "").casefold()
                body = chunk["text"].split("\n", 1)[-1].strip()
                for sent in re.split(r"(?<=[.!?])\s+", body):
                    sent = sent.strip()
                    if (
                        len(sent) > 20
                        and not contains_drug_dosage(sent)
                        and "you have" not in sent.casefold()
                        and "diagnosis" not in sent.casefold()
                    ):
                        entry = (sent, cid)
                        all_sents.append(entry)
                        if any(k in sec for k in ("home", "care", "relief", "diet", "lifestyle", "hydration", "soothe", "aid")):
                            care_sents.append(entry)
                        elif any(k in sec for k in ("doctor", "emergency", "warning", "red flag", "consult", "seek")):
                            doc_sents.append(entry)
                        else:
                            overview_sents.append(entry)

            if not all_sents:
                continue

            def score_s(entry):
                words = {w.casefold() for w in re.findall(r"\b[a-zA-Z]{3,}\b", entry[0])}
                return len(q_words.intersection(words))

            used = set()
            primary = max(all_sents, key=score_s)
            short_ans = f"{primary[0].rstrip('.')} [{primary[1]}]."
            used.add(primary[0])
            citations = {primary[1]}

            gen_choices = [c for c in overview_sents if c[0] not in used] or [c for c in all_sents if c[0] not in used]
            gen_info = ""
            if gen_choices:
                ch_gen = max(gen_choices, key=score_s)
                gen_info = f"{ch_gen[0].rstrip('.')} [{ch_gen[1]}]."
                used.add(ch_gen[0])
                citations.add(ch_gen[1])

            care_choices = [c for c in care_sents if c[0] not in used] or [c for c in all_sents if c[0] not in used]
            self_care = ""
            if care_choices:
                ch_care = max(care_choices, key=score_s)
                self_care = f"{ch_care[0].rstrip('.')} [{ch_care[1]}]."
                used.add(ch_care[0])
                citations.add(ch_care[1])

            doc_choices = [c for c in doc_sents if c[0] not in used]
            doc_info = ""
            if doc_choices:
                ch_doc = max(doc_choices, key=score_s)
                doc_info = f"{ch_doc[0].rstrip('.')} [{ch_doc[1]}]."
                used.add(ch_doc[0])
                citations.add(ch_doc[1])

            # Prepare evidence payload
            evidence_payload = [
                {
                    "chunk_id": c["chunk_id"],
                    "source": c["source"],
                    "url": c["url"],
                    "section": c["section"],
                    "text": c["text"],
                }
                for c in matching_chunks[:4]
            ]

            input_obj = {
                "question": q,
                "language": "en",
                "script": "en",
                "ledger_summary": f"Active Symptoms: {topic}",
                "last_turns": [],
                "evidence": evidence_payload,
            }

            output_obj = {
                "short_answer": short_ans,
                "general_information": gen_info,
                "self_care": self_care,
                "when_to_see_doctor": doc_info,
                "citations": sorted(list(citations)),
                "disclaimer": "This is general health information, not a diagnosis.",
                "abstained": False,
                "abstention_reason": None,
            }

            records.append({
                "id": f"m3_{len(records)+1:04d}",
                "topic": topic,
                "input": input_obj,
                "output": output_obj,
            })

    return records


def main():
    random.seed(42)
    records = build_m3_records()
    random.shuffle(records)

    split_idx = int(len(records) * 0.85)
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)

    with OUT_TRAIN.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with OUT_VAL.open("w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "dataset_name": "MedDriftGuard M3 Clinical Generation Dataset",
        "description": "High-quality evidence-bound clinical Q&A pairs covering 30+ domains from MedlinePlus, WHO, CDC, MoHFW.",
        "num_train": len(train_records),
        "num_val": len(val_records),
        "total": len(records),
        "zero_dosing_enforced": True,
        "zero_diagnosis_enforced": True,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"M3 dataset created successfully: {len(train_records)} train, {len(val_records)} val (Total: {len(records)}).")


if __name__ == "__main__":
    main()
