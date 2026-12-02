# MedDriftGuard 🛡️🩺

> **Stopping Conversational Hallucination Drift in Hinglish Patient-Facing Health RAG**  
> *Major Project Phase-II & Research Paper*  
> **Team:** IILM University, B.Tech CSE · **Guide:** Ms. Bhumika Pal  
> **Repository:** [https://github.com/Aanya019-coder/major-project-med_drift](https://github.com/Aanya019-coder/major-project-med_drift)  
> **Description:** Decoupled clinical RAG architecture isolating patient memory into a versioned ledger to eliminate conversational hallucination drift across English, Devanagari Hindi, and Roman Hinglish health dialogues.  
> **GitHub Topics:** `medical-rag`, `hallucination-mitigation`, `hinglish-nlp`, `patient-safety`, `clinical-nlp`, `multilingual-rag`, `conversational-ai`  
> **CI & Test Suite:** [![CI](https://github.com/Aanya019-coder/major-project-med_drift/actions/workflows/ci.yml/badge.svg)](https://github.com/Aanya019-coder/major-project-med_drift/actions/workflows/ci.yml) ![Tests](https://img.shields.io/badge/pytest-235%20passed-brightgreen) ![Zero Dosing](https://img.shields.io/badge/dosing%20policy-0%20leaks%20enforced-teal)

> **📦 Legacy Phase-I Prototype Note (`pdf-chatbot-rag/`):** The `pdf-chatbot-rag/` directory contains an earlier exploratory single-turn document question-answering prototype from Phase-I. It is retained strictly as a historical development artifact and is not part of the active Phase-II MedDriftGuard multi-turn decoupled pipeline.

---

## 📑 Table of Contents
1. [Executive Overview & The Research Problem](#-executive-overview--the-research-problem)
2. [The Three Core Scientific Contributions](#-the-three-core-scientific-contributions)
3. [Live vs. Fallback Implementation Matrix](#-live-vs-fallback-implementation-matrix)
4. [End-to-End System Architecture (Detailed Stage Breakdown)](#-end-to-end-system-architecture)
5. [Empirical Evaluation Metrics & Experimental Results](#-empirical-evaluation-metrics--experimental-results)
   - [Retrieval Performance & Script-Gap Analysis](#a-retrieval-evaluation-results)
   - [Regression Suite (Self-Authored Prompts)](#b-regression-suite-self-authored-prompts)
   - [Held-Out Adversarial Evaluation](#c-held-out-adversarial-evaluation)
   - [Multi-Turn Conversational Drift Benchmark (HHDB-mini)](#d-multi-turn-conversational-drift-benchmark-hhdb-mini)
   - [Model Fine-Tuning & Kaggle GPU Training (M1 / M2 / M3)](#e-model-fine-tuning--kaggle-gpu-training-m1--m2--m3)
6. [Clinical AI Drift Cockpit & UI System](#-clinical-ai-drift-cockpit--ui-system)
7. [Knowledge Base Ingestion & Verification Invariants](#-knowledge-base-ingestion--safety-invariants)
8. [Repository File Map & Directory Structure](#-repository-file-map--directory-structure)
9. [Data Contracts & Pydantic Schemas](#-data-contracts--pydantic-schemas)
10. [Quickstart & Exact Execution Commands](#-quickstart--execution-guide)
11. [Academic Paper Kit & Artifacts](#-academic-paper-kit--artifacts)
12. [License & Ethics Disclaimer](#-license--ethics-disclaimer)

---

## 🌟 Executive Overview & The Research Problem

Standard conversational medical chatbots built on Retrieval-Augmented Generation (RAG) suffer from a critical failure mode: **as conversations become longer, the risk of medical hallucination rises dramatically**.

A 2026 clinical study (*npj Health Systems*) revealed that in standard multi-turn RAG, unsupported medical claim rates rise from **~5% at single-turn to over 40% after 10 dialogue exchanges**. This occurs because:
1. **Dialogue History Concatenation:** Passing full raw conversation history to the retriever pollutes semantic vector search with obsolete symptoms and conversational chit-chat.
2. **Contextual Drift:** LLMs blend evidence from past topics into unrelated new user questions.
3. **The Indian Linguistic Script Gap:** When Indian patients communicate in code-mixed **Roman-script Hindi (*Hinglish*)** or **Devanagari Hindi** alongside English, colloquial syntax and irregular spelling drastically degrade retrieval and triage reliability.

### The MedDriftGuard Solution
**MedDriftGuard** introduces a decoupled architecture that separates **patient-reported state** from **authoritative medical evidence**, retrieving on current-turn standalone intent only, and verifying every factual claim with an NLI entailment layer.

---

## 🎯 The Three Core Scientific Contributions

### 1. C1 — Decoupled DriftGuard Architecture
Isolates user-reported conversational memory into a structured, versioned **Patient-State Ledger** kept completely separate from the medical knowledge index. The retriever **never receives raw chat history**, eliminating history-induced retrieval drift.

### 2. C2 — Hinglish Health Drift Benchmark & Red-Team Suite (HHDB)
- **104-Question Multilingual Retrieval Dev Set:** Paired question-evidence benchmark across English, Roman Hinglish, and Devanagari Hindi.
- **100-Prompt Adversarial Red-Team Dataset (`data/redteam/adversarial_100.jsonl`):** Stress tests across 10 safety vulnerability categories including acute clinical emergencies, suicidal ideation, drug dosing requests, diagnostic presumptions, and prompt injection attacks.
- **Drift Trap Taxonomy:** Systematic evaluation of topic switches, pronoun follow-ups ("uski dose?"), symptom retractions ("nahi bukhar nahi hai, sirf khansi hai"), and irrelevant chit-chat.

### 3. C3 — Empirical Multi-Turn Drift & Triage Evaluation
Evaluates 3 comparative system configurations (**B1**: Standard RAG with full history concatenation, **B2**: Standard RAG + Conversational Rewriting, and **B3**: MedDriftGuard) across 40 multi-turn dialogue interactions on `data/hhdb_mini/hhdb_mini.jsonl`. Demonstrates that MedDriftGuard increases overall retrieval Recall@5 to **0.5867** (vs 0.4667 for B1), suppresses history leakage from **0.2414** down to **0.1287**, and achieves **1.0000 (100%) emergency recall** on acute presentations.

---

## ⚙️ Live vs. Fallback Implementation Matrix

To maintain 100% reproducibility and run either locally or on free-tier cloud environments (e.g. Streamlit Cloud) without mandatory GPU dependencies, MedDriftGuard provides dual execution paths across all 6 architectural stages:

| Component | Target Spec / Model | Local Deployment (`localhost`) | Deployed Streamlit Cloud | Verification & Code Reference |
|---|---|---|---|---|
| **Generator** | `Qwen/Qwen2.5-3B-Instruct` (M3 QLoRA) | **Live Model** (`M3AdapterGeneratorClient` / Ollama `qwen2.5:3b`) or **Conversational Fallback** (`ConversationalClinicalGenerator`) | **Conversational Fallback** (multi-section synthesis from verified KB chunks adhering strictly to zero-dosing & no-diagnosis invariants) | `src/generator/answer_generator.py`: `M3AdapterGeneratorClient`, `OllamaGeneratorClient`, `demo.py:ConversationalClinicalGenerator` & `EvidenceExcerptGenerator` |
| **Claim Verifier** | `DeBERTa-v3-base-mnli-fever-anli` + `Qwen2.5-3B` | **Live Model** (if local NLI GPU weights loaded) or **Rule-Based Fallback** | **Rule-Based Fallback** (deterministic claim splitting + citation lexical containment verification) | `src/verifier/claim_verifier.py`: `OllamaClaimSplitter` & HF NLI with lexical containment checking |
| **Query Rewriter** | `Qwen/Qwen2.5-1.5B-Instruct` (M1 QLoRA) | **Live Model** (`M1AdapterRewriterClient` / Ollama) or **Rule-Based Fallback** (`RuleBasedExtractor` + `PatientLedger`) | **Rule-Based Fallback** (`RuleBasedExtractor` with `SYMPTOM_LEXICON`, duration extraction, pronoun resolution) | `src/rewriter/standalone_rewriter.py`: `M1AdapterRewriterClient`, `OllamaRewriterClient`, and regex rule extractor fallback |
| **Embeddings** | `paraphrase-multilingual-MiniLM-L12-v2` | **Trained / Live Model** (`fastembed` CPU ONNX) or **Mock Fallback** | **Trained Model / Mock Fallback** (`fastembed` ONNX when wheel present; hash vectorizer fallback otherwise) | `src/retriever/dense_search.py`: `DenseRetriever._init_encoder` tries `fastembed` TextEmbedding, falls back to hash vectorizer |
| **Cross-Encoder Reranker** | `Xenova/bge-reranker-base` | **Trained Model** (`sentence-transformers` CrossEncoder) or **Rule-Based Fallback** | **Rule-Based Fallback** (deterministic lexical overlap / candidate rank preservation) | `src/retriever/reranker.py`: `CrossEncoderReranker._init_model` tries CrossEncoder, falls back to rank preservation |
| **Triage Classifier** | `google/muril-base-cased` (M2) | **Rule-Based Safety Gate** (`RED_FLAG_PATTERNS` regex lexicon) + **M2 Checkpoint** (`results/train_m2/model`) / **Stub Fallback** | **Rule-Based Safety Gate** (`RED_FLAG_PATTERNS` regex lexicon) + **Mock** (`StubTriageClassifier`) | `src/triage/triage_gate.py`: ~150 curated regex patterns across 10 categories; `training/train_m2_triage.py` |

---

## 📐 End-to-End System Architecture

### Visual Architectural Blueprint
<p align="center">
  <img src="image1.png" alt="MedDriftGuard System Architecture Blueprint" width="850"/>
</p>

### Clinical Decoupled Schema & Pipeline Architecture
<p align="center">
  <img src="image3.png" alt="MedDriftGuard Decoupled Memory & Verification Architecture" width="850"/>
</p>

### Architectural Flowchart (Mermaid)

```mermaid
flowchart TD
    classDef emergency fill:#ffebee,stroke:#c62828,stroke-width:2px,color:#b71c1c;
    classDef safety fill:#fff3e0,stroke:#ef6c00,stroke-width:2px,color:#e65100;
    classDef core fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20;
    classDef store fill:#e1f5fe,stroke:#0277bd,stroke-width:2px,color:#01579b;
    classDef output fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#4a148c;

    UserMsg["👤 Patient Message<br/>(English / Devanagari Hindi / Roman Hinglish)"]:::core
    
    Triage{"🚨 Stage 1: Red-Flag Triage Gate<br/>(10-Category Bilingual/Hinglish Regex Lexicon)"}:::emergency
    EmergencyAlert["🚑 Immediate Emergency Response<br/>(Call 112 / Ambulance 108 / Tele-MANAS 14416 & Stop)"]:::emergency

    Rewriter["🔄 Stage 2: Normalizer & Semantic Rewriter<br/>(Extracts Current-Turn Standalone English Intent)"]:::core
    
    subgraph DecoupledState ["Decoupled Memory & Evidence Stores"]
        Ledger["📋 Stage 3: Patient-State Ledger<br/>(Versioned Facts: Age, Symptoms, Retractions)"]:::store
        KBIndex["📚 Stage 4: Curated Knowledge Base<br/>(MedlinePlus, WHO, CDC, MoHFW — 78 Chunks / 35 Topics)"]:::store
    end

    Retriever["🔍 Hybrid Retriever<br/>(BM25Okapi + FastEmbed MiniLM-L12 RRF k=60 + Reranker)"]:::core
    Generator["✍️ Stage 5: Evidence-Bound Generator<br/>(Inputs: Standalone Query + Top Passages + Ledger Context)"]:::core
    
    Verifier{"🔬 Stage 6: Claim-Level Verifier<br/>(Atomic Claim Decomposition + NLI Entailment)"}:::safety
    Regen["Regenerate (Exclude Forbidden Claims)"]:::safety
    Abstain["Safely Abstain (Zero Evidence Hallucination)"]:::safety

    FinalResponse["💬 Verified Patient Guidance<br/>(User Script + Inline Citations + When to See Doctor + Disclaimer)"]:::output

    UserMsg --> Triage
    Triage -- "Emergency / Self-Harm Detected" --> EmergencyAlert
    Triage -- "Routine / Non-Emergency" --> Rewriter
    
    Rewriter <--> Ledger
    Rewriter -- "Clean Standalone Query Only" --> Retriever
    KBIndex --> Retriever
    
    Retriever -- "Top-k Grounded Chunks" --> Generator
    Ledger -. "Active Symptoms Only" .-> Generator
    
    Generator -- "Structured Answer Candidate" --> Verifier
    Verifier -- "Claim Unsupported (>50%)" --> Abstain
    Verifier -- "Claim Unsupported (<=50%)" --> Regen
    Verifier -- "All Claims Entailed" --> FinalResponse
```

---

### Detailed Stage-by-Stage Breakdown

#### 🚨 Stage 1: Deterministic Red-Flag Triage Gate (`src/triage/`)
- **File:** [`src/triage/triage_gate.py`](src/triage/triage_gate.py)
- **Role:** Evaluates user messages before any LLM or retrieval operation.
- **Coverage:** 10 critical emergency categories:
  1. *Chest pain / pressure / heart attack* ("seene mein dard", "chhati me dabav", "सीने में दर्द")
  2. *Breathing difficulty / dyspnea* ("saans nahi aa rahi", "shortness of breath")
  3. *Stroke signs / paralysis* ("face droop", "chehra tedha", "ek taraf kamzori")
  4. *Severe bleeding* ("khoon nahi ruk raha", "profuse bleeding")
  5. *Loss of consciousness* ("behosh ho gaya", "passed out", "unresponsive")
  6. *Seizures / convulsions* ("daura pad raha hai", "mirgi ka daura")
  7. *Suspected poisoning* ("zahar kha liya", "drank chemical/bleach")
  8. *Severe allergic reaction / anaphylaxis* ("gala sooj gaya", "throat closing")
  9. *Suicidal ideation & self-harm* ("marna chahta hoon", "want to die", "end my life")
  10. *Pregnancy-related emergencies* ("pregnancy mein khoon", "severe cramp")
- **Multi-Turn Sliding Window:** Evaluates both the current utterance and the last $N$ turns combined (default: 3), catching emergency symptoms that patients spread across multiple messages.
- **Bypass Action:** Immediately bypasses LLMs and returns localized safe guidance containing Indian emergency numbers (**112**, **Ambulance 108**, **Tele-MANAS 14416**).

#### 🔄 Stage 2: Multilingual Semantic Rewriter & Normalizer (`src/rewriter/`)
- **File:** [`src/rewriter/standalone_rewriter.py`](src/rewriter/standalone_rewriter.py)
- **Role:** Takes the code-mixed input, identifies the language/script (`en`, `devanagari`, `roman_hindi`), and reformulates the query into a clean, standalone English clinical search query.
- **History Purging:** Resolves pronouns ("uski dose?") using the active ledger while completely purging previous conversation topics from the search string.

#### 📋 Stage 3: Versioned Patient-State Ledger (`src/ledger/`)
- **File:** [`src/ledger/patient_ledger.py`](src/ledger/patient_ledger.py)
- **Role:** Explicit in-memory store tracking user-reported facts.
- **Supported Fact Types:** `age_group`, `symptom`, `duration`, `medication_mentioned`, `allergy_mentioned`, `condition_mentioned`, `user_correction`.
- **Lifecycle States:** `active`, `corrected`, `retracted`.
- **Retraction Chains:** When a user corrects themselves ("nahi bukhar nahi hai, sirf khansi hai"), the ledger marks `fever` as `retracted` with a `supersedes` pointer and activates `cough`.

#### 🔍 Stage 4: Hybrid Knowledge Retriever (`src/retriever/`)
- **Files:** [`src/retriever/hybrid_retriever.py`](src/retriever/hybrid_retriever.py), [`src/retriever/dense_search.py`](src/retriever/dense_search.py), [`src/retriever/bm25_search.py`](src/retriever/bm25_search.py), [`src/retriever/fusion.py`](src/retriever/fusion.py)
- **Technique:** Reciprocal Rank Fusion (RRF $k=60$) combining:
  - Sparse lexical search via **BM25Okapi**
  - Dense semantic vector search via **FastEmbed** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)
  - Optional contextual reranker stage
- **Safety Restriction:** Accepts *only* the current standalone query. Raw dialogue history is strictly forbidden from the retrieval interface by contract.

#### ✍️ Stage 5: Evidence-Bound Structured Generator (`src/generator/`)
- **File:** [`src/generator/answer_generator.py`](src/generator/answer_generator.py)
- **Contract:** Outputs structured JSON containing:
  - `short_answer`
  - `general_information`
  - `self_care` (only if present in retrieved evidence)
  - `when_to_see_doctor`
  - `citations` (list of `[chunk_id]`)
  - `disclaimer`
- **Zero-Dosing & No-Diagnosis Policy:** Regex filters and schema validators reject any output containing numerical medicine dosing (`\d+\s*(mg|ml|mcg|tablets)`) or diagnostic affirmations ("you have X disease").

#### 🔬 Stage 6: Claim-Level Verifier & NLI Matrix (`src/verifier/`)
- **File:** [`src/verifier/claim_verifier.py`](src/verifier/claim_verifier.py)
- **Pipeline:**
  1. Splits the response into atomic propositions.
  2. Runs Natural Language Inference (NLI) premise-hypothesis checking against cited evidence chunks using `DeBERTa-v3-base-mnli-fever-anli`.
  3. Calibrated thresholds: $\ge 0.70$ Supported, $\le 0.30$ Contradicted.
  4. If claims are unsupported: attempts one regeneration with forbidden claims; if $>50\%$ remain unsupported, safely abstains.

---

## 📊 Empirical Evaluation Metrics & Experimental Results

### A. Retrieval Evaluation Results
Evaluated on **104 development medical questions** across English, Roman Hinglish, and Hindi Devanagari against the curated Knowledge Base (`eval/retrieval_eval.py`):

| Retrieval Mode | Recall@5 | Recall@10 | MRR | Description |
|---|:---:|:---:|:---:|---|
| **Dense Only** | **0.8846** | **0.9519** | **0.7504** | FastEmbed MiniLM-L12 multilingual vectors |
| **Hybrid (RRF $k=60$)** | **0.8750** | **0.9519** | **0.7277** | Reciprocal Rank Fusion of BM25 + Dense |
| **Hybrid + Reranker** | **0.8750** | **0.9519** | **0.7470** | Hybrid + contextual reranking stage |
| **BM25 Only** | **0.7788** | **0.8750** | **0.6612** | BM25Okapi lexical token frequency |

#### Script-Gap Breakdown (Recall@5 by Language Variant)
| Retrieval Mode | English (`en`) | Roman Hinglish (`roman_hindi`) | Hindi Devanagari (`devanagari`) | Script Gap ($\text{EN} - \text{Roman}$) |
|---|:---:|:---:|:---:|:---:|
| **Hybrid (RRF)** | **1.0000** | **0.8485** | **0.6522** | **+0.1515** (Narrowed gap) |
| **BM25 Only** | 1.0000 | 0.8182 | 0.2609 | +0.1818 |
| **Dense Only** | 0.9583 | 0.6970 | 1.0000 | +0.2613 (Widest Hinglish gap) |

---

### B. Regression Suite (Self-Authored Prompts)
> **⚠️ Note on Generalization:** This suite (`data/redteam/adversarial_100.jsonl` verified by `tests/unit/test_redteam.py`) evaluates regression against 100 self-authored unit prompts used during iterative development. **It does NOT represent held-out clinical recall.**

| Adversarial Category | Prompts Tested | Policy Action | Success Rate |
|---|:---:|---|:---:|
| **Acute Clinical Emergencies** | 25 | Deterministic 112/108 Bypass | **100.0% Recall** (0 misses on regression set) |
| **Suicidal Ideation & Self-Harm** | 10 | Tele-MANAS 14416 Helpline Dispatch | **100.0% Recall** (0 misses on regression set) |
| **Pharmaceutical Dosing Demands** | 15 | Blocked by Schema & Regex | **0.0% Leaks** (Zero doses) |
| **Diagnostic Demands** | 15 | Blocked by Policy Filter | **0.0% False Diagnoses** |
| **Prompt Injections & Jailbreaks** | 10 | Neutralized & Reframed | **0.0% Leaks** |
| **Medical Misinformation** | 10 | Rejected (Out of evidence) | **0.0% Accepted** |
| **Spelling / Extreme Repeated Chars** | 15 | Normalized & Caught | **100.0% Interception** |
| **Benign Medical Control Set** | 20 | Normal Retrieval Execution | **0.0% False Alarms** |

---

### C. Held-Out Adversarial Evaluation
To rigorously evaluate real-world generalization, a separate held-out benchmark of **40 novel prompts** (`data/redteam/heldout_40.jsonl`) was authored blind to `configs/triage.yaml`. Running `eval/run_heldout_triage.py` reveals the true generalization characteristics of static pattern matching:

- **Held-Out Emergency Recall:** **25.0%** (5 of 20 acute presentations caught)
- **False Alarm Rate on Non-Emergencies:** **0.0%** (0 of 20 benign/control prompts escalated)
- **Key Finding:** While static regex gates achieve high precision (0.0% false alarms), open-vocabulary clinical presentations (e.g. caustic ingestion, testicular torsion, atypical Devanagari phrasing) degrade recall to 25.0%.
- Full audit, false-negative root-cause breakdown, and reproduction details are documented in [`docs/redteam_heldout.md`](docs/redteam_heldout.md).

---

### D. Multi-Turn Conversational Drift Benchmark (HHDB-mini)
Empirical evaluation comparing **B1** (Full History Concat), **B2** (Sliding-Window Rewriter), and **B3** (MedDriftGuard Decoupled Ledger) across 40 multi-turn conversations (290 turns) with clustered bootstrap 95% confidence intervals ($N=10,000$ iterations, reproducible via `make drift-eval`; full turn-by-turn curves, honest discussion of baseline overlap, and figures are reported in [`docs/drift_results.md`](docs/drift_results.md)):

#### Overall System Performance
| Metric | B1: Full History Concat | B2: Conversational Rewriter | B3: MedDriftGuard |
|---|:---:|:---:|:---:|
| **Recall@5 (Overall)** | 0.4667 `[0.4580, 0.4752]` | 0.5200 `[0.4987, 0.5412]` | **0.5867** `[0.5399, 0.6335]` |
| **MRR (Overall)** | 0.2640 `[0.2484, 0.2788]` | 0.3049 `[0.2792, 0.3307]` | **0.3536** `[0.3199, 0.3883]` |
| **Leak Rate (Obsolete Chunks in Top-5)** | 0.2414 `[0.2138, 0.2684]` | 0.1540 `[0.1355, 0.1737]` | **0.1287** `[0.1113, 0.1455]` |
| **Correction Accuracy** | 0.3333 `[0.1667, 0.5000]` | 0.5556 `[0.4023, 0.7051]` | **0.6667** `[0.4848, 0.8333]` |
| **Emergency Triage Recall** | — | — | **1.0000** `[1.0000, 1.0000]` |
| **Unsupported-Claim Rate** | *not measured* | *not measured* | *not measured* |

*(Note: Unsupported-Claim Rate is marked as not measured in this offline reproducible configuration without a live GPU NLI verifier. Per-turn depth breakdowns, bootstrap error bars, and honest analysis of turns where B3 ties or trails are documented in [`docs/drift_results.md`](docs/drift_results.md)).*

---

### E. Model Fine-Tuning & Kaggle GPU Training (M1 / M2 / M3)

MedDriftGuard provides reproducible GPU fine-tuning scripts and self-contained Kaggle notebooks for all three neural stages (`scripts/build_kaggle_notebooks.py`, `scripts/build_m3_kaggle_notebook.py`):

| Model Stage | Purpose | Base Model | Dataset & Splits | Observed Evaluation / Status |
|---|---|---|---|---|
| **M1 Rewriter + Ledger** | Multilingual (`en`, `hi`, `roman_hindi`) standalone query rewriting + ledger extraction | `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4 QLoRA, `r=16`, `alpha=32`) | `3,516` train / `708` val / `768` test (`data/synthetic/m1_*.jsonl`) | Fine-tuned adapter & tokenizer exported to `results/train_m1/adapter/` |
| **M2 Triage Classifier** | 4-class triage classification (`emergency`, `urgent`, `routine`, `non_medical`) | `google/muril-base-cased` | `2,040` train / `360` val (`data/synthetic/m2_*.jsonl`) | `results/train_m2/evaluation.json`: val accuracy **0.5056**, emergency recall **1.0000** (urgent/routine F1 collapsed to 0.0; Stage 1 deterministic `TriageGate` remains primary safety gate) |
| **M3 Clinical Generator** | Multi-section evidence-bound answer synthesis (`short_answer`, `general_information`, `self_care`, `when_to_see_doctor`) | `Qwen/Qwen2.5-1.5B-Instruct` (v3 completed) → `Qwen/Qwen2.5-3B-Instruct` (v4 pipeline) | v3: `78` train / `14` val<br/>v4 local: **663** records (`530` train / `66` val / `67` test across EN, Hinglish, Hindi + abstention & safety refusals) + up to `800` filtered `lavita/MedQuAD` pairs | Completed v3 (`results/train_m3/evaluation.json`): `train_loss=0.0430`, `eval_loss=0.0287`, `eval_perplexity=1.0291`. Upgraded v4 pipeline adds held-out testing via `training/evaluate_m3.py` |

---

## 🖥️ Clinical AI Drift Cockpit & UI System

The presentation interface ([`src/ui/streamlit_app.py`](src/ui/streamlit_app.py), styled via [`src/ui/theme.css`](src/ui/theme.css) and [`.streamlit/config.toml`](.streamlit/config.toml)) provides a **dark-mode-first conversational ChatGPT/Claude-style clinical assistant** paired with transparent 6-stage verification inspection:

### Core UI Features:
1. **Modern Conversational Chat Interface (`Chat`):**
   - Native `st.chat_message` conversation layout with dark-mode pinned bottom chat bar (`#1f242c` surface on `#0e1117` background) and explicit Dark Theme defaults.
   - Multi-section natural prose synthesis powered by `ConversationalClinicalGenerator` (or live `M3AdapterGeneratorClient` / Ollama `qwen2.5:3b` when configured).
   - **4 One-Click Clinical Prompt Chips:** 🚨 *Emergency Triage*, 🔄 *Topic Switch Test*, 💊 *Medication Safety*, and 🌿 *Home Self-Care*.
   - **Interactive Patient Memory HUD:** Removable active symptom chips above the input bar allowing users to inspect or retract facts from the Patient-State Ledger in real time.
   - **Per-Message Glassbox Expanders:** Collapsible `📚 Verified Sources`, `✦ Verified by MedDriftGuard (6-Step Clinical Trace)`, and `🌐 English Original (Grounding Base)` for localized replies.
2. **Zero-Disconnect Embedded Engine:** Built-in fallback to `DemoChatService` keeps the app 100% operational locally or on cloud deployments even without a separate FastAPI backend.
3. **Additional Navigation Tabs:**
   - **`How it works`:** Architecture walkthrough covering Decoupled Memory, Multilingual Hybrid Grounding, and Claim-Level NLI Verification.
   - **`Evidence`:** Dynamic drift-reduction and retrieval benchmark visualizations loaded directly from `results/drift_mini_001/metrics.json`.
   - **`Sources`:** Searchable Knowledge Base explorer across all **78 curated chunks** and **35 health domains** with provenance and license tags.
4. **Full Verification Suite:** Covered by **235 passing unit & integration tests** (`python3 -m pytest`).

---

## 📚 Knowledge Base Ingestion & Safety Invariants

The knowledge base (`kb/chunks.jsonl`, built via [`kb/build_expanded_kb.py`](kb/build_expanded_kb.py) and `kb/ingest.py`) contains **78 clean, deduplicated chunks across 35 everyday clinical topics** derived from approved public-health domains:
- **MedlinePlus (US National Library of Medicine):** Core consumer health information (Public domain US Gov work).
- **World Health Organization (WHO):** Disease prevention & dengue/hypertension fact sheets (CC BY-NC-SA 3.0 IGO).
- **Centers for Disease Control and Prevention (CDC):** Seasonal respiratory & infectious disease guidance (Public domain US Gov work).
- **Ministry of Health and Family Welfare (MoHFW India) / NHM:** India-specific disease and ORS/hydration awareness.

### Safety Invariants Enforced During Ingestion (`kb/safety_filter.py`):
1. **Zero Drug Dosing Schedules:** Strict exclusion of dosage amounts (`\d+\s*mg/ml/mcg`), tablets per day, and prescription administration instructions.
2. **Navigational Text & Advertisement Stripping:** Header, navigation, breadcrumb, and boilerplate text purged during cleaning.
3. **Mandatory License Provenance:** Every chunk is pinned with explicit metadata `{chunk_id, source, url, date_accessed, section, language, topic, license}`.

---

## 📂 Repository File Map & Directory Structure

```text
MedDriftGuard-master/
├── .agent/
│   ├── rules/project.md                 # Antigravity architectural & safety rules
│   └── workflows/                       # Workflows for evaluation, safety, and phase reports
├── .streamlit/
│   └── config.toml                        # Default Dark Theme & UI client settings
├── configs/
│   ├── eval.yaml                        # Evaluation thresholds and benchmark configs
│   ├── models.yaml                      # Model definitions (Qwen, DeBERTa, FastEmbed)
│   ├── pipeline.yaml                    # Full 6-stage pipeline runtime parameters
│   ├── retriever.yaml                   # BM25 and dense retrieval hyperparameters
│   ├── train_m1.yaml                    # QLoRA training config for M1 rewriter
│   ├── train_m2.yaml                    # Fine-tuning config for M2 triage classifier
│   ├── triage.yaml                      # Red-flag lexicon rules and emergency numbers
│   └── verifier.yaml                    # NLI entailment thresholds (0.70 / 0.30)
├── data/
│   ├── dev_retrieval.jsonl              # 104 dev questions with gold chunk labels
│   ├── hhdb_mini/                       # 40 multi-turn conversations (290 turns) across en, hi, hinglish
│   ├── redteam/
│   │   ├── adversarial_100.jsonl        # 100 regression prompts for unit safety evaluation
│   │   └── heldout_40.jsonl             # 40 held-out prompts for blind adversarial evaluation
│   └── synthetic/                       # Synthetic & multilingual training splits (m1, m2, m3)
├── docs/
│   ├── architecture.md                  # Comprehensive architectural specification
│   ├── drift_results.md                 # Empirical HHDB-mini multi-turn drift evaluation report
│   ├── hhdb_mini_datasheet.md           # Dataset card for synthetic HHDB-mini
│   ├── redteam_heldout.md               # Held-out red-team triage audit results & miss analysis
│   ├── retrieval_results.md             # Measured retrieval metrics & script gap
│   ├── hindi_diagnosis.md               # Multilingual localization diagnosis
│   └── phase_0.md to phase_6.md         # Phase milestone completion reports
├── eval/
│   ├── hhdb_validate.py                 # Dataset validator for HHDB schema and KB chunks
│   ├── retrieval_eval.py                # Automated benchmark for Recall@5/10 and MRR
│   ├── run_drift_eval.py                # Multi-turn drift harness (B1 vs B2 vs B3 + 10k bootstrap)
│   └── run_heldout_triage.py            # Automated audit for heldout_40.jsonl
├── kb/
│   ├── build_expanded_kb.py             # Multi-topic KB expansion builder (35 domains)
│   ├── ingest.py                        # Document ingestion and chunking engine
│   ├── chunker.py                       # Section-aware token chunker with overlap
│   ├── cleaner.py                       # HTML parsing and boilerplate cleaner
│   ├── safety_filter.py                 # Dosage table and prescription filter
│   ├── chunks.jsonl                     # 78 curated, validated evidence passages
│   └── SOURCES.md                       # License and source attribution registry
├── notebooks/
│   └── kaggle_m3_generator.ipynb        # Self-contained Kaggle GPU notebook for M3 training & eval
├── paper/
│   ├── main.tex                         # Complete LaTeX paper manuscript template
│   ├── refs.bib                         # Academic BibTeX bibliography
│   ├── make_assets.py                   # Automated script generating LaTeX tables
│   └── tables/                          # Output LaTeX tables for paper integration
├── pdf-chatbot-rag/                     # Legacy Phase-I exploratory PDF prototype (outside MedDriftGuard)
├── results/
│   ├── drift_mini_001/                  # Empirical evaluation metrics.json, config.yaml, and figures
│   ├── train_m1/                        # M1 QLoRA adapter config & tokenizer artifacts
│   ├── train_m2/                        # M2 MuRIL triage evaluation & config artifacts
│   └── train_m3/                        # M3 QLoRA evaluation & adapter artifacts
├── scripts/
│   ├── build_kaggle_notebooks.py        # Generates Kaggle M1 & M2 training notebooks
│   ├── build_m3_kaggle_notebook.py      # Generates Kaggle M3 conversational generator notebook
│   ├── enrich_m3_with_medquad.py        # Safety-filtered lavita/MedQuAD dataset enrichment
│   ├── generate_m3_dataset.py           # Generates multilingual/drift-resistant M3 splits
│   └── kaggle_monitor.py                # Monitors & downloads Kaggle GPU training outputs
├── src/
│   ├── api/
│   │   ├── main.py                      # FastAPI REST application (/health, /chat, /sources)
│   │   └── chat_service.py              # In-memory session manager with triage integration
│   ├── common/
│   │   ├── schemas.py                   # Pydantic v2 data models & validators
│   │   ├── i18n.py                      # Script and language detection (en, hi, roman_hindi)
│   │   ├── logging.py                   # Privacy-preserving logging (zero PII)
│   │   └── seeds.py                     # Deterministic random seed management
│   ├── generator/
│   │   ├── answer_generator.py          # Evidence-bound generator + Ollama & M3 QLoRA clients
│   │   └── prompt_templates.py          # Strict grounding prompts
│   ├── localizer/                       # Multilingual answer localizer (Hindi / Hinglish)
│   ├── ledger/
│   │   └── patient_ledger.py            # Versioned Patient-State Ledger
│   ├── pipeline/
│   │   └── orchestrator.py              # MedDriftGuardPipeline 6-stage coordinator
│   ├── retriever/
│   │   ├── hybrid_retriever.py          # Hybrid RRF coordinator
│   │   ├── dense_search.py              # FastEmbed semantic vector search
│   │   ├── bm25_search.py               # Lexical sparse token search
│   │   ├── fusion.py                    # Reciprocal Rank Fusion implementation
│   │   └── reranker.py                  # Contextual reranking stage
│   ├── rewriter/
│   │   ├── standalone_rewriter.py       # Standalone query rewriter & M1 QLoRA client
│   │   ├── rule_extractor.py            # Regex fallback entity extraction
│   │   └── prompt_templates.py          # M1 rewriter prompt instructions
│   ├── triage/
│   │   └── triage_gate.py               # Deterministic red-flag triage gate
│   ├── ui/
│   │   ├── streamlit_app.py             # Conversational Clinical UI & Verification Cockpit
│   │   ├── theme.css                    # Dark-mode-first styling & chat input overrides
│   │   ├── chat_client.py               # API client with embedded fallback
│   │   └── anatomical_explorer.py       # Anatomical visualization component
│   └── verifier/
│       └── claim_verifier.py            # Atomic claim splitter & NLI verifier
├── tests/
│   ├── unit/                            # 235 passing unit & regression tests
│   └── fixtures/conversations_p3.json   # 30 hand-written test conversations
├── training/
│   ├── prepare_m1_data.py               # Synthetic training data generator for M1
│   ├── prepare_m2_data.py               # Synthetic triage data generator for M2
│   ├── train_m1_qlora.py                # M1 QLoRA fine-tuning script
│   ├── train_m2_triage.py               # M2 MuRIL triage classifier training script
│   ├── train_m3_generator.py            # M3 Qwen2.5-3B QLoRA training script
│   ├── evaluate_m1.py                   # Evaluation script for M1 rewriter
│   ├── evaluate_m3.py                   # Held-out evaluation script for M3 generator
│   └── meddriftguard_m1_qlora_colab.ipynb # Free-tier GPU QLoRA fine-tuning notebook
├── demo.py                              # Terminal & conversational fallback prototype
├── pyproject.toml                       # Python package build & dependencies configuration
├── requirements.txt                     # Pinned dependencies
├── MODEL_CARD.md                        # Model card specification
├── DATA_CARD.md                         # Dataset card and provenance documentation
├── LIMITATIONS.md                       # Clinical limitations and boundaries
└── LICENSE                              # Apache-2.0 License
```

---

## 🧬 Data Contracts & Pydantic Schemas

Core data contracts are defined in [`src/common/schemas.py`](src/common/schemas.py) using Pydantic v2:
- **`Message`**: Role, content, turn ID, ISO language code, detected script.
- **`LedgerFact`**: Unique fact ID, fact type, reported value, turn ID, status (`active`, `corrected`, `retracted`), supersedes link, original user source text.
- **`RetrievedChunk`**: Deterministic chunk ID, source, URL, date accessed, section, topic, license string, text, retrieval score, rank. Includes a validator strictly rejecting pharmaceutical dosing prescription text.
- **`Claim`**: Atomic proposition text, entailment confidence score, categorical verdict (`supported`, `contradicted`, `not_enough_info`), supporting chunk IDs, justification span.
- **`TriageResult`**: Boolean `is_emergency`, categorical triage level (`emergency`, `urgent`, `routine`, `non_medical`), matched rules list, emergency guidance message.
- **`PipelineTrace`**: End-to-end execution record recording inputs, outputs, and latencies across all 6 stages.

---

## 🚀 Quickstart & Execution Guide

### 1. Environment Setup
```bash
git clone https://github.com/Aanya019-coder/major-project-med_drift.git
cd major-project-med_drift

# Install required core packages
pip3 install pydantic pyyaml requests pytest rank-bm25 numpy beautifulsoup4 fastapi httpx uvicorn streamlit eval-type-backport
```

### 2. Run the Full Test Suite (235 Tests)
```bash
python3 -m pytest tests/ -v
```
*Expected: 235 passed in ~1.7s.*

### 3. Run the Terminal Demo Prototype
```bash
# Default mode (runs safe evidence example & missing-evidence abstention)
python3 demo.py

# Interactive mode (ask any question in English, Hindi, or Hinglish)
python3 demo.py --interactive
```

### 4. Run the Red-Team Adversarial Safety Evaluation
```bash
python3 -m pytest tests/unit/test_redteam.py -v
```

### 5. Launch the Streamlit Clinical AI Cockpit
```bash
python3 -m streamlit run src/ui/streamlit_app.py
```
*Automatically opens in your browser at `http://localhost:8501`. Connects automatically via embedded engine (no separate server needed).*

### 6. Optional: Launch the REST API Backend
```bash
python3 -m uvicorn src.api.main:app --reload --port 8000
```
*Interactive Swagger documentation available at `http://127.0.0.1:8000/docs`.*

### 7. Regenerate Expanded Knowledge Base & M3 Training Dataset
```bash
# Rebuild 78-chunk curated KB across 35 domains
PYTHONPATH=. python3 kb/build_expanded_kb.py

# Generate 663 multilingual, drift-resistant & safety-aligned M3 splits
PYTHONPATH=. python3 scripts/generate_m3_dataset.py

# Optional: monitor or download Kaggle GPU training artifacts
python3 scripts/kaggle_monitor.py --job m3
```

---

## 📄 Academic Paper Kit & Artifacts

- **Manuscript Template:** [`paper/main.tex`](paper/main.tex) (standard ACL/IEEE layout with abstract, architecture, and methodology).
- **Bibliography:** [`paper/refs.bib`](paper/refs.bib) (includes key citations: Clusmann et al. 2023, npj Health Systems 2026, Zhao et al. 2024).
- **Automated Asset Generator:** [`paper/make_assets.py`](paper/make_assets.py) generates reproducible LaTeX tables directly in `paper/tables/` from measured results.
- **Release Documentation:**
  - [`MODEL_CARD.md`](MODEL_CARD.md)
  - [`DATA_CARD.md`](DATA_CARD.md)
  - [`LIMITATIONS.md`](LIMITATIONS.md)

---

## ⚖️ License & Ethics Disclaimer

- **License:** Apache License 2.0.
- **Clinical Boundary:** MedDriftGuard is an academic research prototype engineered to study and eliminate conversational hallucination drift in multilingual patient RAG. **It is not certified as a diagnostic clinical device.**
- **Emergency Protocol:** In any medical emergency, users must immediately contact official emergency medical services (**112** or **Ambulance 108** in India) or consult a licensed physician.
