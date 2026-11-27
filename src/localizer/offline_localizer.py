"""
Deterministic offline localizer using reviewed i18n dictionaries and medical glossary.
Guarantees reliable operation without external LLM dependencies.
"""

from __future__ import annotations

import re
from typing import Any
from src.common.i18n import ScriptType, load_i18n_config, load_medical_glossary, normalize_script_name
from src.common.schemas import StructuredAnswer
from src.localizer.safety import LocalizationSafetyValidator, format_safe_fallback


# Curated sentence-level phrase mappings for core KB passages
PHRASE_MAPPINGS: dict[str, dict[str, str]] = {
    # Cough & Hydration (med_cough_0002)
    "staying well-hydrated helps thin secretions in your throat and airways, making it easier to cough up phlegm": {
        "devanagari": "भरपूर पानी और तरल पदार्थ पीने से आपके गले और सांस की नलियों में बलगम पतला होता है, जिससे खांसी के साथ बलगम बाहर निकलना आसान हो जाता है।",
        "roman_hindi": "Kafi paani aur liquid peene se gale aur saans ki naliyon mein balgam patla hota hai, jisse khansi mein balgam nikalna aasan ho jata hai.",
    },
    # Fever temperature (med_fever_0002)
    "what is normal for you may be a little higher or lower than the average normal temperature of 98.6 f (37 c)": {
        "devanagari": "आपके शरीर का सामान्य तापमान 98.6 F (37 C) के औसत सामान्य तापमान से थोड़ा कम या ज़्यादा हो सकता है।",
        "roman_hindi": "Aapke shareer ka normal temperature 98.6 F (37 C) ke average normal temperature se thoda kam ya zyada ho sakta hai.",
    },
    # Acidity / GERD (moh_acidity_and_gerd_0001)
    "acidity, clinically known as acid reflux or gastroesophageal reflux disease (gerd), occurs when stomach acid frequently flows back into the tube connecting your mouth and stomach (esophagus)": {
        "devanagari": "एसिडिटी, जिसे चिकित्सकीय भाषा में एसिड रिफ्लक्स या जीईआरडी (GERD) कहा जाता है, तब होती है जब पेट का तेज़ाब बार-बार भोजन नली (ग्रासनली) में वापस ऊपर आने लगता है।",
        "roman_hindi": "Acidity, jise medically acid reflux ya GERD kaha jata hai, tab hoti hai jab pet ka acid bar-bar khane ki nali (food pipe) mein upar aane lagta hai.",
    },
    # Dengue symptoms (who_dengue_awareness_0002)
    "mild dengue manifests with a sudden onset of high fever (40 c / 104 f) accompanied by at least two of the following: severe headache, pain behind the eyes (retro-orbital pain), muscle and joint aches (sometimes called breakbone fever), nausea, vomiting, swollen glands, and rash": {
        "devanagari": "सामान्य डेंगू में अचानक तेज़ बुखार (40 C / 104 F) के साथ निम्नलिखित में से कम से कम दो लक्षण होते हैं: गंभीर सिरदर्द, आंखों के पीछे दर्द, मांसपेशियों और जोड़ों में दर्द, जी मिचलाना, उल्टी, ग्रंथियों में सूजन और त्वचा पर दाने।",
        "roman_hindi": "Mild dengue mein achanak tez bukhar (40 C / 104 F) ke saath inme se kam se kam do lakshan hote hain: tez sirdard, aankhon ke peeche dard, jodon aur manspeshiyon mein dard, ulti, ji michlana aur skin par rash.",
    },
    # Cough definition (med_cough_0001)
    "a cough is your body's way of clearing foreign substances and mucus from your lungs and upper airway passages": {
        "devanagari": "खांसी आपके शरीर की फेफड़ों और ऊपरी श्वसन मार्ग से बाहरी तत्वों और बलगम को बाहर निकालने की एक स्वाभाविक प्रक्रिया है।",
        "roman_hindi": "Khansi aapke shareer ki fefadon aur saans ki nali se bahari cheezon aur balgam ko saaf karne ka ek natural tareeqa hai.",
    },
}


class OfflineLocalizer:
    """Offline deterministic localizer driven by glossary and verified templates."""

    def __init__(self, base_dir: Any = None):
        self.base_dir = base_dir

    def localize(
        self,
        answer: StructuredAnswer,
        target_script: str | ScriptType,
    ) -> StructuredAnswer:
        script = normalize_script_name(target_script)
        if script == "en":
            # Target is English, return unmodified
            answer.target_script = "en"
            answer.english_original = answer.to_text()
            return answer

        i18n = load_i18n_config(script, self.base_dir)
        disclaimer = i18n.get("disclaimer", "यह सामान्य स्वास्थ्य जानकारी है, निदान नहीं।")

        # Case 1: Abstention
        if answer.abstained:
            reason = i18n.get("abstention", {}).get(
                "insufficient_evidence",
                "उपलब्ध स्रोतों में इसका सुरक्षित उत्तर देने के लिए पर्याप्त जानकारी नहीं है।",
            )
            return StructuredAnswer(
                short_answer=reason,
                general_information="",
                self_care="",
                when_to_see_doctor="",
                citations=[],
                disclaimer=disclaimer,
                abstained=True,
                abstention_reason=reason,
                target_script=script,
                english_original=answer.to_text(),
                fallback_used=False,
            )

        # Case 2: Content localization
        english_original = answer.to_text()

        def translate_section(text: str) -> str | None:
            if not text.strip():
                return ""
            # Strip trailing English disclaimer if present in section
            cleaned_text = re.sub(
                r"This is general health information, not a diagnosis\.?",
                "",
                text,
                flags=re.IGNORECASE,
            ).strip()

            # Preserve citations: map "[chunk_id]"
            citations_found = re.findall(r"\[([\w-]+)\]", cleaned_text)
            core_text = re.sub(r"\s*\[[\w-]+\]", "", cleaned_text).strip()
            citation_suffix = " ".join(f"[{c}]" for c in citations_found)

            lookup_key = re.sub(r"\s+", " ", core_text.lower().strip().rstrip("."))
            if lookup_key in PHRASE_MAPPINGS:
                translated = PHRASE_MAPPINGS[lookup_key].get(script, core_text)
                return f"{translated} {citation_suffix}".strip() if citation_suffix else translated

            # Unmapped phrase in offline mode: return None to trigger safe fallback
            # (Rule 6: Never show broken or mixed output silently)
            return None

        localized_short = translate_section(answer.short_answer)
        localized_gen = translate_section(answer.general_information)
        localized_self_care = translate_section(answer.self_care)
        localized_doctor = translate_section(answer.when_to_see_doctor)

        # If any non-empty section could not be safely localized offline, use safe fallback
        if any(sec is None for sec in (localized_short, localized_gen, localized_self_care, localized_doctor)):
            return format_safe_fallback(answer, script, reason="Unmapped phrase in offline mode")

        candidate = StructuredAnswer(
            short_answer=localized_short or "",
            general_information=localized_gen or "",
            self_care=localized_self_care or "",
            when_to_see_doctor=localized_doctor or "",
            citations=list(answer.citations),
            disclaimer=disclaimer,
            abstained=False,
            abstention_reason=None,
            target_script=script,
            english_original=english_original,
            fallback_used=False,
        )

        # Validate with safety rules
        is_valid, violations = LocalizationSafetyValidator.validate(answer, candidate)
        if not is_valid:
            return format_safe_fallback(answer, script, reason=f"Offline validator: {violations}")

        return candidate
