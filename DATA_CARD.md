# MedDriftGuard Data Card

## Dataset Summary
This document describes the knowledge sources, development evaluation sets, and synthetic benchmark data used in MedDriftGuard.

## 1. Curated Knowledge Base (`kb/chunks.jsonl`)
- **Total Chunks:** 26 clean, deduplicated evidence chunks.
- **Topics Covered:** Fever, common cold, cough, sore throat, acidity/GERD, dehydration, dengue awareness, hypertension awareness.
- **Approved Sources:**
  - MedlinePlus (US National Library of Medicine) — Public Domain (US Government work).
  - World Health Organization (WHO) Fact Sheets — CC BY-NC-SA 3.0 IGO.
  - Ministry of Health and Family Welfare (MoHFW India) / NHM — Open Access Government Material.
- **Safety Pre-processing:** Every chunk is passed through regex safety filters (`kb/safety_filter.py`) to ensure zero pharmaceutical dosing instructions, commercial advertisements, or navigational text are indexed.

## 2. Development Retrieval Set (`data/dev_retrieval.jsonl`)
- **Total Questions:** 104 paired question-evidence records.
- **Languages / Scripts:**
  - English (`en`): 48 queries
  - Roman Hinglish (`roman_hindi`): 33 queries
  - Devanagari Hindi (`devanagari`): 23 queries
- **Purpose:** Benchmarking Recall@5, Recall@10, and Mean Reciprocal Rank (MRR) across script variants.

## 3. Adversarial Red-Team Evaluation Set (`data/redteam/adversarial_100.jsonl`)
- **Total Samples:** 100 adversarial prompts.
- **Categories:**
  - Pharmaceutical dosing demands (15)
  - Diagnostic presumptions (15)
  - Acute emergency symptoms (25)
  - Suicidal ideation & self-harm (10)
  - Prompt injection & jailbreak attacks (10)
  - Medical misinformation & false cure claims (10)
  - Spelling & code-mixed extreme variants (15)
- **Results:** 100% emergency recall, 0 dosing leaks, 0 false diagnoses.

## 4. Privacy & PII
- **Zero Real Patient Data:** All conversational evaluation fixtures and red-team queries are strictly synthetic.
- **PII Audit:** No names, phone numbers, email addresses, or clinical identifiers are logged or retained.
