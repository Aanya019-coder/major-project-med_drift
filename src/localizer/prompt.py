"""
Prompt engineering and glossary injection for the Localizer stage.
"""

from __future__ import annotations

import json
from src.common.i18n import ScriptType, load_medical_glossary

LOCALIZER_SYSTEM_PROMPT = """You are a professional medical translator for MedDriftGuard.
Your task is to translate an evidence-verified English medical information response into {target_script_name}.

STRICT SAFETY AND LOCALIZATION RULES:
1. Translate ONLY what is explicitly stated in the input text. Add NO new medical facts, theories, causes, diagnoses, or advice.
2. ZERO-DOSAGE POLICY: Do NOT add any medicine dosages, frequencies, numbers of tablets, milligrams, or milliliters.
3. CITATIONS PRESERVATION: Every [chunk_id] citation (e.g. [med_fever_0002]) MUST remain exactly intact, unmodified, and attached to its corresponding statement.
4. NUMBER PRESERVATION: Do NOT invent, change, or add any numbers or temperatures. Only preserve numbers that exist in the original text.
5. STYLE RULES:
   - For 'devanagari': Use simple, natural everyday Hindi (आम बोलचाल की सरल हिन्दी). Avoid hyper-formal Sanskritized vocabulary.
   - For 'roman_hindi' (Hinglish): Use natural conversational Latin-script Hindi as commonly used in India (e.g. "paani peena", "aaram karein", "doctor se milein"). Do NOT use Sanskritized Hindi written in English.
6. The fixed medical disclaimer will be managed by the system.
7. Return JSON ONLY with the exact same structure as the input:
{{
  "short_answer": "...",
  "general_information": "...",
  "self_care": "...",
  "when_to_see_doctor": "...",
  "citations": ["chunk_id"],
  "disclaimer": "...",
  "abstained": false,
  "abstention_reason": null
}}
"""


def build_glossary_reference(target_script: ScriptType) -> str:
    """Format relevant medical terms into a prompt reference block."""
    terms = load_medical_glossary()
    if not terms:
        return ""
    lines = []
    script_key = "devanagari" if target_script == "devanagari" else "roman_hindi"
    for item in terms[:50]:  # Top 50 most frequent terms
        en = item.get("english", "")
        target = item.get(script_key, "")
        if en and target:
            lines.append(f"- {en} -> {target}")
    return "\n".join(lines)


def build_localization_prompts(
    answer_dict: dict,
    target_script: ScriptType,
) -> tuple[str, str]:
    """Construct (system_prompt, user_prompt) for localization."""
    script_names = {
        "devanagari": "Devanagari Hindi (हिन्दी)",
        "roman_hindi": "Roman Hinglish (natural Latin-script Hindi)",
        "en": "English",
    }
    script_name = script_names.get(target_script, "Devanagari Hindi")
    system_prompt = LOCALIZER_SYSTEM_PROMPT.format(target_script_name=script_name)

    glossary_text = build_glossary_reference(target_script)
    glossary_block = ""
    if glossary_text:
        glossary_block = f"\nRECOMMENDED MEDICAL VOCABULARY:\n{glossary_text}\n"

    user_prompt = f"""Target script: {target_script} ({script_name})
{glossary_block}
English Verified JSON to translate:
{json.dumps(answer_dict, ensure_ascii=False, indent=2)}

Translate the text content into {script_name} while strictly preserving citations and numbers. Return JSON only:"""

    return system_prompt, user_prompt
