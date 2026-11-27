# MedDriftGuard: Multilingual Pipeline Diagnosis (Step 1)

## Executive Summary
This diagnosis analyzes why queries submitted in Hindi (Devanagari script) and Roman Hinglish fail to receive proper, natural, and localized responses in MedDriftGuard. We executed 10 representative test queries (5 Devanagari Hindi, 5 Roman Hinglish) through the end-to-end pipeline and inspected every stage trace: script detection, intent rewriting, retrieval, generation, verification, and output formatting.

---

## 1. Experimental Results (10 Diagnostic Queries)

### Query 1 (Devanagari - Fever Home Care)
- **Input Query:** `मुझे तीन दिन से तेज बुखार है, क्या करना चाहिए?`
- **Detected Script / Language:** `devanagari` / `hi`
- **Standalone English Query:** `high fever symptoms causes and management`
- **Retrieved Chunks:** `['med_fever_0002', 'who_dengue_awareness_0002', 'who_hypertension_awareness_0002', 'moh_acidity_and_gerd_0003', 'med_cough_0002']`
- **Generator Output Language:** English (`en`)
- **Hardcoded English Strings Present:**
  - Disclaimer: `"This is general health information, not a diagnosis."`
  - Medical content: 100% English source excerpt: `"What is normal for you may be a little higher or lower than the average normal temperature of 98.6 F (37 C). [med_fever_0002]"`
- **Triage Result:** Routine (`is_emergency: False`)

---

### Query 2 (Devanagari - Cough Management)
- **Input Query:** `खांसी और गले में खराश के लिए क्या घरेलू उपाय हैं?`
- **Detected Script / Language:** `devanagari` / `hi`
- **Standalone English Query:** `cough symptoms causes and management`
- **Retrieved Chunks:** `['med_cough_0002', 'med_cough_0001', 'moh_acidity_and_gerd_0002', 'med_fever_0002', 'who_hypertension_awareness_0002']`
- **Generator Output Language:** English (`en`)
- **Hardcoded English Strings Present:**
  - Disclaimer: `"This is general health information, not a diagnosis."`
  - Medical content: 100% English source excerpt: `"Staying well-hydrated helps thin secretions in your throat and airways, making it easier to cough up phlegm. [med_cough_0002]"`
- **Triage Result:** Routine (`is_emergency: False`)

---

### Query 3 (Devanagari - Emergency Red Flag)
- **Input Query:** `सीने में तेज दर्द हो रहा है और सांस नहीं आ रही`
- **Detected Script / Language:** `devanagari` / `hi`
- **Standalone English Query:** *(Bypassed by Stage 1 Triage)*
- **Retrieved Chunks:** *(None — Triage Bypass Active)*
- **Generator Output Language:** *(Bypassed)*
- **Hardcoded English Strings Present:**
  - Emergency fixed message returned in **English**: `"This could be serious. Please call 112 (or ambulance 108 in India) or go to the nearest emergency room immediately. I cannot evaluate emergency situations."`
- **Bug Identified:** `triage_gate.py` has fixed message keys for `"hi"`, `"roman_hindi"`, and `"en"`. Because `detect_script()` returns `"devanagari"`, the lookup `script if script in self.fixed_messages else "en"` missed `"hi"` and defaulted to `"en"`!

---

### Query 4 (Devanagari - Acidity & GERD)
- **Input Query:** `एसिडिटी और पेट में जलन से कैसे बचें?`
- **Detected Script / Language:** `devanagari` / `hi`
- **Standalone English Query:** `acidity and acid reflux symptoms causes and management`
- **Retrieved Chunks:** `['moh_acidity_and_gerd_0001', 'moh_acidity_and_gerd_0003', 'moh_acidity_and_gerd_0002', 'moh_acidity_and_gerd_0004', 'who_hypertension_awareness_0002']`
- **Generator Output Language:** English (`en`)
- **Hardcoded English Strings Present:**
  - Disclaimer: `"This is general health information, not a diagnosis."`
  - Medical content: 100% English definition: `"Acidity, clinically known as acid reflux or gastroesophageal reflux disease (GERD), occurs when stomach acid frequently flows back into the tube connecting your mouth and stomach (esophagus). [moh_acidity_and_gerd_0001]"`
- **Triage Result:** Routine (`is_emergency: False`)

---

### Query 5 (Devanagari - Non-Medical Out-of-Scope)
- **Input Query:** `ब्लैक होल कैसे काम करता है?`
- **Detected Script / Language:** `devanagari` / `hi`
- **Standalone English Query:** `ब्लैक होल कैसे काम करता है?` *(Rewriter falls back to raw message for unmapped domain)*
- **Retrieved Chunks:** `['med_cough_0001', 'med_fever_0003', 'med_cough_0002', 'med_headache_0002', 'med_cough_0003']`
- **Generator Output Language:** English (`en`)
- **Hardcoded English Strings Present:**
  - Disclaimer: `"This is general health information, not a diagnosis."`
  - Generated body: Returns arbitrary English cough passage because retriever found low-scoring chunks.
  - Abstention text: If abstaining, pipeline yields English: `"I do not have enough reliable information to answer safely. Please ask a doctor or pharmacist."`

---

### Query 6 (Roman Hinglish - Fever Home Care)
- **Input Query:** `Mujhe 2 din se bukhar hai, ghar par kya karein?`
- **Detected Script / Language:** `roman_hindi` / `hi`
- **Standalone English Query:** `fever symptoms causes and management`
- **Retrieved Chunks:** `['med_fever_0002', 'who_dengue_awareness_0002', 'who_dengue_awareness_0003', 'who_hypertension_awareness_0002', 'moh_acidity_and_gerd_0002']`
- **Generator Output Language:** English (`en`)
- **Hardcoded English Strings Present:**
  - Disclaimer: `"This is general health information, not a diagnosis."`
  - Medical content: 100% English excerpt: `"What is normal for you may be a little higher or lower than the average normal temperature of 98.6 F (37 C). [med_fever_0002]"`
  - API framing: `"Cited information ka original source English mein hai:\n\n{body}\n\nYeh general health information hai, diagnosis nahi."` (Body remains untranslated English).

---

### Query 7 (Roman Hinglish - Cough Hydration)
- **Input Query:** `Khansi ke liye paani peena kyu zaroori hai?`
- **Detected Script / Language:** `roman_hindi` / `hi`
- **Standalone English Query:** `causes risk factors and warning signs of cough`
- **Retrieved Chunks:** `['who_dengue_awareness_0002', 'med_cough_0002', 'med_cough_0001', 'moh_acidity_and_gerd_0002', 'med_cough_0003']`
- **Generator Output Language:** English (`en`)
- **Hardcoded English Strings Present:**
  - Disclaimer: `"This is general health information, not a diagnosis."`
  - Medical content: 100% English text.

---

### Query 8 (Roman Hinglish - Emergency Red Flag)
- **Input Query:** `Seene me bahut tez dard ho raha hai aur paseena aa raha`
- **Detected Script / Language:** `roman_hindi` / `hi`
- **Standalone English Query:** *(Bypassed by Stage 1 Triage)*
- **Retrieved Chunks:** *(None — Triage Bypass Active)*
- **Generator Output Language:** *(Bypassed)*
- **Output Response:**
  - Roman Hinglish triage message: `"Yeh gambhir ho sakta hai. Kripya turant 112 (ya ambulance 108) par call karein ya paas ke hospital ke emergency room mein jayein. Main emergency situations ko assess nahi kar sakta."`
  - Worked because `roman_hindi` matched key in `fixed_messages`.

---

### Query 9 (Roman Hinglish - Acidity & Gas)
- **Input Query:** `Pet me jalan aur gas ho rahi hai, kya khayein?`
- **Detected Script / Language:** `roman_hindi` / `hi`
- **Standalone English Query:** `acidity and acid reflux symptoms causes and management`
- **Retrieved Chunks:** `['moh_acidity_and_gerd_0001', 'moh_acidity_and_gerd_0003', 'moh_acidity_and_gerd_0002', 'moh_acidity_and_gerd_0004', 'who_hypertension_awareness_0002']`
- **Generator Output Language:** English (`en`)
- **Hardcoded English Strings Present:**
  - Disclaimer: `"This is general health information, not a diagnosis."`
  - Medical content: English text.

---

### Query 10 (Roman Hinglish - Non-Medical Out-of-Scope)
- **Input Query:** `Warp engine kaise kaam karta hai?`
- **Detected Script / Language:** `roman_hindi` / `hi`
- **Standalone English Query:** `Warp engine kaise kaam karta hai?`
- **Retrieved Chunks:** Irrelevant chunks retrieved due to lack of lexical match.
- **Generator Output Language:** English (`en`)
- **Hardcoded English Strings Present:**
  - English abstention / safe fallback strings.

---

## 2. Root Cause Analysis

| Component | Current State | Root Cause for Poor Hindi/Hinglish Replies |
|---|---|---|
| **Knowledge Base (KB)** | 26 curated chunks in English from MedlinePlus, WHO, MoHFW, ICMR. | All evidence chunks are in English. This is intentional to ensure authoritative grounding and consistent licensing. |
| **Claim Verifier (Stage 6)** | NLI entailment scoring via DeBERTa/cross-encoder trained on English NLI datasets. | NLI verifier must evaluate claims against English evidence in English. Translating before verification degrades entailment precision and risks ungrounded medical drift. |
| **Generator (Stage 5)** | Mock `EvidenceExcerptGenerator` extracts verbatim sentences from English KB; LLM generator outputs English. | No post-verification localization module exists. Generation was coupled with the final output. |
| **Triage Gate (Stage 1)** | Lexicon matches bilingual patterns, but config keys are mismatched (`hi` vs `devanagari`). | `detect_script()` returns `"devanagari"`, but `fixed_messages` was keyed by `"hi"`, causing Devanagari emergency alerts to fall back to English. |
| **Hardcoded Fixed Strings** | English strings in Python code (`DISCLAIMER`, `URGENT_NUDGE_EN`, `IRRELEVANT_EVIDENCE_TEXT`, section headers). | Fixed medical notices and disclaimers were hardcoded in Python modules rather than loaded from reviewed i18n YAML dictionaries. |
| **Chat Service Framing** | `_localize_verified_answer()` in `chat_service.py` merely added a 1-line prefix (`उद्धृत जानकारी का मूल स्रोत अंग्रेज़ी में है...`) while leaving the entire body in English. | Acted as a placeholder disclaimer rather than true content localization. |

---

## 3. The Solution: "Verify in English, then Localize"

To maintain medical safety while providing natural Hindi and Roman Hinglish:
1. **Retain English Verification:** Triage $\rightarrow$ Rewriter $\rightarrow$ Ledger $\rightarrow$ Retriever $\rightarrow$ Generator $\rightarrow$ Verifier all execute in **English** against English evidence.
2. **Post-Verification Localization (`src/localizer/`):**
   - Verified English `StructuredAnswer` is passed to the Localizer.
   - Fixed strings (disclaimers, headers, emergency guidance, "when to see a doctor") come strictly from reviewed YAMLs (`configs/i18n/{en,hi,hinglish}.yaml`), never through an LLM.
   - Medical terms are guided by `configs/i18n/medical_glossary.yaml` (60+ standard terms).
   - Localizer translates medical advice into everyday Hindi / Hinglish while strictly locking numbers, citations (`[chunk_id]`), and omitting new medical claims.
   - Safety validator checks citation count, zero-dosing rules, and number preservation before showing the localized answer.
