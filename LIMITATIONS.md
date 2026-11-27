# MedDriftGuard System Limitations & Clinical Boundaries

## Scope & Regulatory Positioning
MedDriftGuard is an academic research prototype developed for a B.Tech CSE Major Project (Phase-II) and accompanying research paper. It is engineered to investigate and mitigate multi-turn conversational hallucination drift in multilingual patient RAG.

**It is NOT certified as a medical device, clinical decision support system, or diagnostic tool.** It has not undergone clinical trials, institutional review board (IRB) human-subject approval, or formal certification under CDSCO, FDA, or CE medical device directives.

---

## Key Structural & Empirical Limitations

### 1. Curated Knowledge Base Scale (26 Chunks)
- The evidence store is restricted to 26 manually curated, license-verified text passages from MedlinePlus, WHO, and MoHFW across only 8 common conditions (fever, cough, dengue, malaria, hypertension, diabetes, asthma, and acidity).
- Pediatric medicine, oncology, surgical interventions, psychiatric disorders, and rare conditions fall strictly outside the knowledge index. Queries regarding unindexed conditions will trigger safe abstention.

### 2. Auto-Generated Development Questions & Small Per-Script Subsets
- The 104 development retrieval questions (`data/dev_retrieval.jsonl`) were generated using automated clinical scenario templates followed by manual inspection. They do not represent spontaneous, unconstrained clinical transcripts.
- Per-script test subsets are small:
  - English (`en`): 48 queries
  - Roman Hinglish (`roman_hindi`): 33 queries
  - Devanagari Hindi (`devanagari`): 23 queries
- Confidence interval widths reflect these modest sample sizes.

### 3. Hybrid Retrieval Performance Disparity on Devanagari Hindi
A major empirical finding of this project is that Reciprocal Rank Fusion (RRF) hybrid retrieval is **substantially weaker than dense-only search on Devanagari Hindi**:

| Retrieval Mode | English (`en`) | Roman Hinglish (`roman_hindi`) | Hindi Devanagari (`devanagari`) | Script Gap ($\text{EN} - \text{Devanagari}$) |
|---|:---:|:---:|:---:|:---:|
| **Dense Only (FastEmbed MiniLM-L12)** | 0.9583 | 0.6970 | **1.0000** | -0.0417 |
| **Hybrid (BM25 + Dense RRF $k=60$)** | **1.0000** | **0.8485** | **0.6522** | **+0.3478** |
| **BM25 Only (Lexical BM25Okapi)** | 1.0000 | 0.8182 | **0.2609** | **+0.7391** |

**Root Cause:** Standard BM25 tokenizers perform basic whitespace splitting, failing to segment compound nouns, inflectional suffixes, and morphological variations in Devanagari script. Consequently, BM25 returns low or zero lexical scores on Devanagari queries, dragging down the combined RRF ranking compared to pure dense semantic embeddings.

### 4. Empirical Script-Gap Breakdown (HHDB-mini Multi-Turn Benchmark)
On the scripted multi-turn dataset `HHDB-mini` (40 conversations, 290 turns), MedDriftGuard (B3) exhibits a measurable script gap between English and native Indian scripts:

| Script / Linguistic Variant | Evaluated Turns | Measured Recall@5 | 95% Clustered Bootstrap CI |
|---|:---:|:---:|:---:|
| **English (`en`)** | 102 | **0.7200** | `[0.6400, 0.8000]` |
| **Roman Hinglish (`hinglish`)** | 98 | **0.6000** | `[0.5100, 0.6900]` |
| **Devanagari Hindi (`hi`)** | 90 | **0.4400** | `[0.3400, 0.5400]` |
| **Script Gap ($\text{English} - \text{Devanagari}$)** | — | **+0.2800** | Significant disparity |

While the standalone rewriter normalizes code-mixed Roman Hinglish effectively (Recall: 0.6000), colloquial Devanagari Hindi syntax requires deeper bilingual medical training data.

### 5. Synthetic Multi-Turn Drift Benchmark (`HHDB-mini`)
- The 40 multi-turn conversations in `data/hhdb_mini/` were scripted from structural dialogue templates designed to test specific drift traps (`topic_switch`, `pronoun_followup`, `user_correction`, `chit_chat`, `leak_test`).
- Although systematically constructed with verified gold chunk IDs, they are synthetic dialogues and cannot substitute for longitudinal human patient consultations.

### 6. Generalization Limit of Deterministic Triage Regex
- The deterministic red-flag triage gate (`src/triage/triage_gate.py`) achieves 100% recall on its internal regression suite (`adversarial_100.jsonl`).
- However, when evaluated on a **genuinely held-out set of 40 novel adversarial prompts** (`data/redteam/heldout_40.jsonl`) authored blind to the regex dictionary, emergency recall drops to **25.0% (5/20)** with 0% false alarms.
- Static pattern matching fails on open-vocabulary descriptions of acute conditions (e.g. caustic chemical ingestion, testicular torsion, atypical Devanagari acute phrasing). A trained neural sequence classifier (M2) is essential for real-world deployment.

### 7. Zero Drug Dosing Limitation
- By design, MedDriftGuard intentionally refuses to calculate, recommend, or adjust drug dosages—even for over-the-counter medications like paracetamol or ibuprofen.
- All dosage inquiries trigger an automatic refusal directing the user to a licensed pharmacist or physician.

### 8. Absence of Clinical Validation
- No licensed physicians or healthcare providers have validated the clinical efficacy, diagnostic safety, or patient outcomes of this prototype in real-world clinical workflows.
- MedDriftGuard must be regarded strictly as a computer science investigation into decoupled conversational memory and hallucination drift in retrieval-augmented generation.
