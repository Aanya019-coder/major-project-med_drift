# MedDriftGuard Architecture Specification

## 1. Visual Architecture Diagrams

### System Architecture Blueprint
![MedDriftGuard Architecture Flow](../image1.png)

### Decoupled Memory & Evidence Verification Architecture
![MedDriftGuard Blueprint](../image3.png)

---

## 2. Runtime Flow & Stage Sequence

The trusted execution path across all 6 stages is:

```text
User Message (English / Hindi / Hinglish)
   │
   ├─► [Stage 1: Red-Flag Triage Gate] (Deterministic 10-category lexicon)
   │        ↳ If Emergency / Self-Harm ⇒ Bypasses LLM, returns 112/108/14416 alert & stops
   │
   ├─► [Stage 2: Standalone Query Rewriter]
   │        ↳ Extracts standalone English clinical intent (current turn only)
   │
   ├─► [Stage 3: Patient-State Ledger]
   │        ↳ Versioned fact store (symptoms, duration, allergies, retractions)
   │        ↳ Decoupled completely from knowledge base index
   │
   ├─► [Stage 4: Hybrid Retriever (BM25 + Dense RRF k=60 + Reranker)]
   │        ↳ Queries curated knowledge base (MedlinePlus, WHO, MoHFW, ICMR)
   │        ↳ Strictly rejects dialogue history by contract
   │
   ├─► [Stage 5: Evidence-Bound Generator]
   │        ↳ Structured response constrained strictly to retrieved passages
   │        ↳ Zero-dosing policy & zero-diagnosis validator enforced
   │
   ├─► [Stage 6: Claim Verifier & NLI Matrix]
   │        ↳ Decomposes answer into atomic propositions
   │        ↳ NLI entailment scoring via DeBERTa against cited evidence
   │        ↳ Unsupported claims ⇒ regenerate once ⇒ else safe abstention
   │
   └─► Final Patient Response (User language + [chunk_id] citations + doctor warning + disclaimer)
```

---

## 3. Decoupled Memory Contract

The core architectural invariant is the **strict decoupling of user conversational memory from the evidence retrieval index**:
1. **The Retriever never receives chat history:** Standard RAG concatenates historical dialogue turns into the search query, which distorts dense vector embeddings and retrieves irrelevant passages. MedDriftGuard passes *only* the current standalone query.
2. **The Ledger records only user-stated facts:** The assistant's generated output or potential hallucinations are never copied into the patient ledger.
3. **Retraction Chains:** User corrections (e.g., "nahi bukhar nahi hai, sirf khansi hai") mark previous symptoms as `retracted` with superseding links.

---

## 4. Evidence & Provenance

1. **Curated Public Health Knowledge Base:** The approved registry in `kb/SOURCES.md` defines the evidence boundary. `kb/ingest.py` cleans HTML sources into `RetrievedChunk` models with mandatory license metadata.
2. **Zero-Dosing Pre-filter:** Any source text containing explicit pharmaceutical dosing schedules is stripped during ingestion.
3. **PDF Provenance Adapter (`src/ingest/pdf_processor.py`):** Optional adapter extracting native PDF text with stable chunk IDs and document-level provenance metadata.

---

## 5. Safety & Triage Enforcement

- **Deterministic Triage Gate (`src/triage/`):** 10 safety categories covering acute cardiovascular, respiratory, neurological, allergic, and mental health emergencies. Achieves 100% recall on the 100-prompt red-team benchmark.
- **Multi-turn Sliding Window:** Evaluates current utterance and the last 3 turns combined to catch symptoms spread across multiple turns.
- **Emergency Helpline Dispatch:** Automatically includes Indian emergency numbers (**112**, **Ambulance 108**, **Tele-MANAS 14416**).
