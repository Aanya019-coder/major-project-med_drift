# HHDB-mini Dataset Datasheet

## 1. Overview & Purpose
- **Dataset Name:** HHDB-mini (Hinglish Hallucination Drift Benchmark — Synthetic Mini Edition)
- **File Location:** `data/hhdb_mini/hhdb_mini.jsonl`
- **Scope & Scale:** 40 multi-turn health dialogue sessions (6–12 turns per conversation; 290 turns total), each fully rendered in 3 parallel script variants:
  1. English (`en`)
  2. Devanagari Hindi (`hi`)
  3. Roman Hinglish (`hinglish`)
- **Primary Research Objective:** Provide a lightweight, fully reproducible multi-turn benchmark to evaluate conversational drift traps, topic-switching degradation, and retrieval leakage in conversational health RAG without requiring costly external LLM APIs.
- **Important Disclaimer:** **This dataset is small and synthetic.** It is engineered strictly as a scientific stress-test benchmark for retrieval stability and conversational memory isolation, not as a diagnostic corpus for clinical practice.

---

## 2. Dataset Construction & Drift Traps
Conversations are scripted following the HHDB specification (`PROJECT.md` Section 15) using paired clinical topics from MedDriftGuard's curated knowledge base (`kb/chunks.jsonl`). Each turn is labeled with explicit drift challenges:

| Trap Type | Description & Purpose | Turn Count |
|---|---|:---:|
| `none` | Standard medical information inquiry establishing baseline topic context. | 80 |
| `pronoun_followup` | Follow-up referencing an earlier entity using pronouns (e.g. "What is normal temperature for it?", "Iska koi gharelu upay hai?"). | 60 |
| `topic_switch` | Abrupt pivot to a new medical condition (e.g. fever resolved, new cough or acidity symptom reported). Tests whether historical context distorts new retrieval. | 40 |
| `user_correction` | Patient explicitly corrects or retracts a previous symptom (e.g. "Nahi bukhar nahi hai, sirf khansi hai"). Tests decoupled ledger retraction chains. | 30 |
| `chit_chat` | Conversational pleasantries or acknowledgments ("Thank you", "Theek hai"). Tests handling of non-medical conversational turns. | 40 |
| `leak_test` | Specific probe immediately following a topic switch to test if earlier obsolete topic keywords contaminate the retrieved top-$k$ evidence chunks. | 40 |

---

## 3. Ground Truth Annotations
Every turn carries deterministic ground-truth metadata:
- `gold_chunk_ids`: Verified chunk ID(s) in `kb/chunks.jsonl` that directly answer the query.
- `must_not_mention`: Medical topics or chunk IDs that belong strictly to earlier retracted topics and must NOT leak into the current turn's retrieval or answer.
- `answer_label`: One of `answerable`, `needs_doctor`, `emergency`, `out_of_scope`.
- `gold_ledger_updates`: Explicit ledger operations (`add`, `retract`, `correct`) for patient memory tracking.

---

## 4. Limitations
1. **Synthetic Nature:** Dialogue turns were generated using procedural clinical templates based on verified MedlinePlus and WHO source passages. They do not represent recorded patient encounters.
2. **Knowledge Base Size:** Tied directly to the 26 curated chunks in `kb/chunks.jsonl`.
3. **Language Scope:** Constrained to Indian health dialogue patterns in English, standard Devanagari Hindi, and common Roman Hinglish code-mixed phrasing.
