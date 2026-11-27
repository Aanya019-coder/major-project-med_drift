# MedDriftGuard System Limitations & Clinical Boundaries

## Scope & Purpose
MedDriftGuard is an academic research prototype developed for a B.Tech CSE Major Project (Phase-II) and research paper. It is engineered to study and mitigate conversational hallucination drift in multilingual patient RAG. **It is not certified as a clinical decision support system or medical device.**

## Known Limitations

### 1. Knowledge Base Size
- The local curated knowledge base currently contains 26 chunks from MedlinePlus, WHO, and MoHFW across 8 conditions.
- Queries regarding rare diseases, advanced oncology, specialized pediatrics, or surgical procedures fall outside the knowledge base and will trigger safe abstention.

### 2. Rule Lexicon Coverage
- The deterministic triage gate uses a curated bilingual/Hinglish pattern library of ~150 expressions covering 10 critical emergency categories.
- While it achieved 100% recall on the 100-prompt red-team evaluation set, unusual regional dialects, non-standard slang, or heavily obfuscated typos may require the statistical classifier (M2) to assist.

### 3. Model Inference vs. Deterministic Fallback Mode
- The system includes fully specified interfaces and configuration files for local Ollama LLMs (`qwen2.5:3b`) and DeBERTa NLI models (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`).
- When operating in lightweight offline or embedded demonstration mode without GPU resources, the system utilizes deterministic evidence-excerpt generation and string-level claim verification. Real-world clinical deployment requires live GPU-backed NLI models.

### 4. Zero Drug Dosing Limitation
- By clinical safety policy, MedDriftGuard intentionally refuses to calculate, convert, or recommend medication dosages, even for over-the-counter analgesics.
- Patients inquiring about dosages are redirected to consult a licensed pharmacist or examine the physical manufacturer product label.
