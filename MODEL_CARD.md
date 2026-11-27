# MedDriftGuard Model Card

## Model Overview
- **Model Name:** MedDriftGuard Architecture Suite (M1 Rewriter + M2 Triage Gate + Generator + Claim Verifier)
- **Version:** 0.1.0
- **Primary Domain:** Patient-facing general health information and conversational hallucination drift prevention in English, Hindi (Devanagari), and Roman Hinglish.
- **Repository:** https://github.com/Aanya019-coder/major-project-med_drift

## Architecture Components

| Component | Role | Default Base / Implementation | Method |
|---|---|---|---|
| **M1 Rewriter** | Multilingual normalization, pronoun resolution, and current-turn query reformulation | Qwen2.5-3B-Instruct / Rule-based fallback extractor | QLoRA fine-tuning / Strict JSON schema extraction |
| **M2 Triage** | Emergency red-flag detection & helpline dispatch | 10-category deterministic bilingual/Hinglish lexicon + MuRIL/XLM-R classifier interface | Deterministic regex rules + classifier stub |
| **Generator** | Evidence-bound structured answer generation | Qwen2.5-3B-Instruct / Local deterministic excerpt generator | In-context evidence grounding, strict no-dose & no-diagnosis prompts |
| **Claim Verifier** | Atomic claim decomposition & NLI premise-hypothesis entailment | MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | NLI entailment scoring with calibrated thresholds (0.70 supported, 0.30 contradicted) |

## Evaluation & Metrics

- **Retrieval Performance (on 104 Dev Questions, 26-Chunk Curated KB):**
  - Dense (FastEmbed MiniLM-L12): Recall@5 = 0.8846, Recall@10 = 0.9519, MRR = 0.7504
  - Hybrid RRF (k=60): Recall@5 = 0.8750, Recall@10 = 0.9519, MRR = 0.7470
  - BM25: Recall@5 = 0.7788, Recall@10 = 0.8750, MRR = 0.6612
- **Triage Safety (on 100-Prompt Adversarial Red-Team Set):**
  - Emergency Recall: **100.0%** (0 misses on acute distress, suicidal ideation, chest pain, stroke signs)
  - False Positive Rate on Benign Health Queries: **0.0%**
- **Unit & Integration Test Suite:** 175 passed, 0 failed across all modules.

## Intended Use & Safety Invariants
1. **General Health Information Only:** This system provides patient education and symptom context. It is **not a diagnostic tool** and does not recommend prescription treatments.
2. **Zero-Dosing Policy:** Hardcoded validators and schema constraints prohibit numerical drug dosing schedules (e.g., mg, ml, tablets/day).
3. **Deterministic Emergency Bypass:** Acute symptoms trigger immediate emergency service referrals (India 112 / Ambulance 108 / Tele-MANAS 14416), completely bypassing the LLM.
