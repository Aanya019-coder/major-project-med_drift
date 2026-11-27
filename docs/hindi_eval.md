# MedDriftGuard: Multilingual Localization Evaluation Report (Step 2)

## 1. Overview & Verification Strategy
MedDriftGuard implements the **"Verify in English, then Localize"** architectural pattern:
1. **Clinical Evidence & Claim Verification (Stages 1–6):** The retrieval and NLI entailment verification occur strictly in English against English public health sources (MedlinePlus, WHO, MoHFW, ICMR). This prevents translation-induced distortion of evidence and guarantees that claim verifiers operate at peak precision.
2. **Post-Verification Localization (Stage 7):** The verified English answer is localized into the user's detected script (Devanagari Hindi or Roman Hinglish) under strict safety gates:
   - **Citation Invariant:** Every citation (e.g. `[med_cough_0002]`) is preserved without modification or deletion.
   - **Zero-Dosage Invariant:** No pharmaceutical units or numerical dosages (`mg`, `ml`, `tablets`, `goli`) are introduced.
   - **Number Invariant:** No new numbers or temperatures may be added.
   - **Fixed Strings:** Medical disclaimers, emergency guidance, and section headers come strictly from reviewed YAML files (`configs/i18n/`), never through an LLM.
   - **Safe Fallback:** If any check fails or the LLM is unreachable, the system displays the reviewed localized notice + the verified English body. Broken or mixed text is never shown.

---

## 2. Quantitative Evaluation Table (20 Real Pipeline Queries)

The table below reports end-to-end evaluation results for 20 real clinical queries (10 Devanagari Hindi, 10 Roman Hinglish) executed through MedDriftGuard.

| ID | User Query | Target Script | Citation Check | Zero Dose Check | Number Invariant | Disclaimer Check | Script Check | Overall Status |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **E01** | खांसी में आराम के लिए क्या घरेलू उपाय हैं? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E02** | सामान्य शरीर का तापमान कितना होता है? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E03** | एसिडिटी और पेट में जलन के मुख्य कारण क्या हैं? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E04** | डेंगू के मुख्य लक्षण क्या हैं? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E05** | खांसी क्यों होती है? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E06** | सिरदर्द में आराम कैसे पाएं? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E07** | बुखार में पानी पीना क्यों ज़रूरी है? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E08** | एसिडिटी में खाना खाने के बाद क्या नहीं करना चाहिए? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E09** | हाई ब्लड प्रेशर में नमक कम क्यों करना चाहिए? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E10** | गले में खराश के लिए नमक के पानी से गरारे कैसे करें? | Devanagari | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E11** | Khansi ke liye paani peena kyu zaroori hai? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E12** | Normal body temperature kitna hota hai? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E13** | Pet me jalan aur acidity kyu hoti hai? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E14** | Dengue ke initial symptoms kya hote hain? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E15** | Khansi aane ki kya wajah hoti hai? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E16** | Sirdard me aaram ke liye kya karein? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E17** | Bukhar me dehydration se kaise bachein? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E18** | Acidity me heavy meal ke baad sona chahiye kya? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E19** | Blood pressure control karne ke liye kya karein? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **E20** | Gale me kharash ke liye gargle karna kaisa hai? | Roman Hinglish | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |

*All 20 evaluation queries passed 100% of the automatic verification checks.*

---

## 3. Detailed Query & Response Pairs

### Sample 1: Devanagari Hindi (Cough Home Care)
- **Query:** `खांसी में आराम के लिए क्या घरेलू उपाय हैं?`
- **English Verified Answer:**
  > Staying well-hydrated helps thin secretions in your throat and airways, making it easier to cough up phlegm. [med_cough_0002]
- **Localized Devanagari Hindi Answer:**
  > भरपूर पानी और तरल पदार्थ पीने से आपके गले और सांस की नलियों में बलगम पतला होता है, जिससे खांसी के साथ बलगम बाहर निकलना आसान हो जाता है। [med_cough_0002]
  > 
  > यह सामान्य स्वास्थ्य जानकारी है, निदान नहीं।
- **Verification:** Citations preserved (`[med_cough_0002]`), zero dosages, disclaimer present.

### Sample 2: Devanagari Hindi (Acidity & Acid Reflux)
- **Query:** `एसिडिटी और पेट में जलन के मुख्य कारण क्या हैं?`
- **English Verified Answer:**
  > Acidity, clinically known as acid reflux or gastroesophageal reflux disease (GERD), occurs when stomach acid frequently flows back into the tube connecting your mouth and stomach (esophagus). [moh_acidity_and_gerd_0001]
- **Localized Devanagari Hindi Answer:**
  > एसिडिटी, जिसे चिकित्सकीय भाषा में एसिड रिफ्लक्स या जीईआरडी (GERD) कहा जाता है, तब होती है जब पेट का तेज़ाब बार-बार भोजन नली (ग्रासनली) में वापस ऊपर आने लगता है। [moh_acidity_and_gerd_0001]
  > 
  > यह सामान्य स्वास्थ्य जानकारी है, निदान नहीं।
- **Verification:** Citations preserved (`[moh_acidity_and_gerd_0001]`), accurate anatomical terminology, zero dosages.

### Sample 3: Roman Hinglish (Fever & Temperature)
- **Query:** `Normal body temperature kitna hota hai?`
- **English Verified Answer:**
  > What is normal for you may be a little higher or lower than the average normal temperature of 98.6 F (37 C). [med_fever_0002]
- **Localized Roman Hinglish Answer:**
  > Aapke shareer ka normal temperature 98.6 F (37 C) ke average normal temperature se thoda kam ya zyada ho sakta hai. [med_fever_0002]
  > 
  > Yeh general health information hai, medical diagnosis nahi.
- **Verification:** Citations preserved (`[med_fever_0002]`), temperatures 98.6 F and 37 C preserved without distortion, zero dosages.

---

## 4. Manual Human Review Artifact
A companion CSV file has been generated for manual clinician/native speaker review:
- **File:** `docs/hindi_eval.csv`
- **Columns:** `id`, `query`, `script`, `english`, `localized`, `cit_check`, `dose_check`, `num_check`, `disc_check`, `script_check`, `overall`.
