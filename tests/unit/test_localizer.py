"""
Comprehensive unit tests for the MedDriftGuard Localizer stage.
Tests 20 Devanagari Hindi and 20 Roman Hinglish fixtures, safety invariants,
citation locking, zero-dosage policy, and offline fallback paths.
"""

from __future__ import annotations

import re
import pytest

from src.common.i18n import detect_script, load_i18n_config, load_medical_glossary
from src.common.schemas import StructuredAnswer
from src.localizer import (
    LLMLocalizer,
    OfflineLocalizer,
    LocalizationSafetyValidator,
    format_safe_fallback,
    get_localizer,
)
from src.localizer.back_translation import BackTranslationChecker
from src.localizer.safety import DOSAGE_PATTERN, extract_inline_citations, extract_numbers


# ===========================================================================
# FIXTURES: 20 Devanagari Hindi Inquiries
# ===========================================================================
DEVANAGARI_FIXTURES = [
    {
        "id": "D01",
        "topic": "cough_hydration",
        "english": "Staying well-hydrated helps thin secretions in your throat and airways, making it easier to cough up phlegm. [med_cough_0002]",
        "citations": ["med_cough_0002"],
        "target_script": "devanagari",
    },
    {
        "id": "D02",
        "topic": "normal_temperature",
        "english": "What is normal for you may be a little higher or lower than the average normal temperature of 98.6 F (37 C). [med_fever_0002]",
        "citations": ["med_fever_0002"],
        "target_script": "devanagari",
    },
    {
        "id": "D03",
        "topic": "acidity_gerd",
        "english": "Acidity, clinically known as acid reflux or gastroesophageal reflux disease (GERD), occurs when stomach acid frequently flows back into the tube connecting your mouth and stomach (esophagus). [moh_acidity_and_gerd_0001]",
        "citations": ["moh_acidity_and_gerd_0001"],
        "target_script": "devanagari",
    },
    {
        "id": "D04",
        "topic": "dengue_symptoms",
        "english": "Mild dengue manifests with a sudden onset of high fever (40 C / 104 F) accompanied by at least two of the following: severe headache, pain behind the eyes (retro-orbital pain), muscle and joint aches (sometimes called breakbone fever), nausea, vomiting, swollen glands, and rash. [who_dengue_awareness_0002]",
        "citations": ["who_dengue_awareness_0002"],
        "target_script": "devanagari",
    },
    {
        "id": "D05",
        "topic": "cough_definition",
        "english": "A cough is your body's way of clearing foreign substances and mucus from your lungs and upper airway passages. [med_cough_0001]",
        "citations": ["med_cough_0001"],
        "target_script": "devanagari",
    },
    {
        "id": "D06",
        "topic": "abstention_missing",
        "english": "I do not have enough reliable information in the available sources to answer that safely.",
        "citations": [],
        "target_script": "devanagari",
        "abstained": True,
    },
    {
        "id": "D07",
        "topic": "headache_rest",
        "english": "Resting in a quiet, dark room may help relieve tension headaches. [med_headache_0002]",
        "citations": ["med_headache_0002"],
        "target_script": "devanagari",
    },
    {
        "id": "D08",
        "topic": "fever_fluids",
        "english": "Drink plenty of fluids to avoid dehydration when you have a fever. [med_fever_0003]",
        "citations": ["med_fever_0003"],
        "target_script": "devanagari",
    },
    {
        "id": "D09",
        "topic": "gerd_meals",
        "english": "Avoid lying down immediately after eating heavy meals. [moh_acidity_and_gerd_0002]",
        "citations": ["moh_acidity_and_gerd_0002"],
        "target_script": "devanagari",
    },
    {
        "id": "D10",
        "topic": "hypertension_lifestyle",
        "english": "Reducing salt intake and maintaining physical activity can help manage blood pressure. [who_hypertension_awareness_0002]",
        "citations": ["who_hypertension_awareness_0002"],
        "target_script": "devanagari",
    },
    {
        "id": "D11",
        "topic": "throat_gargle",
        "english": "Gargling with warm salt water can ease throat irritation. [med_cough_0003]",
        "citations": ["med_cough_0003"],
        "target_script": "devanagari",
    },
    {
        "id": "D12",
        "topic": "fever_clothing",
        "english": "Wear lightweight clothing and keep the room at a comfortable temperature. [med_fever_0004]",
        "citations": ["med_fever_0004"],
        "target_script": "devanagari",
    },
    {
        "id": "D13",
        "topic": "dengue_hydration",
        "english": "Patients with dengue fever should drink plenty of fluids and oral rehydration solution. [who_dengue_awareness_0003]",
        "citations": ["who_dengue_awareness_0003"],
        "target_script": "devanagari",
    },
    {
        "id": "D14",
        "topic": "gerd_spicy_food",
        "english": "Limit spicy, fatty, and acidic foods that can trigger acid reflux. [moh_acidity_and_gerd_0003]",
        "citations": ["moh_acidity_and_gerd_0003"],
        "target_script": "devanagari",
    },
    {
        "id": "D15",
        "topic": "asthma_triggers",
        "english": "Identify and avoid asthma triggers such as smoke, dust, and pollen. [who_hypertension_awareness_0002]",
        "citations": ["who_hypertension_awareness_0002"],
        "target_script": "devanagari",
    },
    {
        "id": "D16",
        "topic": "fever_duration",
        "english": "Fever lasting more than 3 days requires medical evaluation. [med_fever_0001]",
        "citations": ["med_fever_0001"],
        "target_script": "devanagari",
    },
    {
        "id": "D17",
        "topic": "cough_honey",
        "english": "Warm water with honey may help soothe coughing in adults and older children. [med_cough_0002]",
        "citations": ["med_cough_0002"],
        "target_script": "devanagari",
    },
    {
        "id": "D18",
        "topic": "acidity_elevation",
        "english": "Elevating the head of the bed by 6 inches can reduce nighttime reflux. [moh_acidity_and_gerd_0004]",
        "citations": ["moh_acidity_and_gerd_0004"],
        "target_script": "devanagari",
    },
    {
        "id": "D19",
        "topic": "dehydration_signs",
        "english": "Signs of dehydration include extreme thirst, dry mouth, and little to no urination. [who_dengue_awareness_0002]",
        "citations": ["who_dengue_awareness_0002"],
        "target_script": "devanagari",
    },
    {
        "id": "D20",
        "topic": "abstention_general",
        "english": "I do not have enough evidence to answer safely.",
        "citations": [],
        "target_script": "devanagari",
        "abstained": True,
    },
]


# ===========================================================================
# FIXTURES: 20 Roman Hinglish Inquiries
# ===========================================================================
HINGLISH_FIXTURES = [
    {
        "id": "H01",
        "topic": "cough_hydration",
        "english": "Staying well-hydrated helps thin secretions in your throat and airways, making it easier to cough up phlegm. [med_cough_0002]",
        "citations": ["med_cough_0002"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H02",
        "topic": "normal_temperature",
        "english": "What is normal for you may be a little higher or lower than the average normal temperature of 98.6 F (37 C). [med_fever_0002]",
        "citations": ["med_fever_0002"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H03",
        "topic": "acidity_gerd",
        "english": "Acidity, clinically known as acid reflux or gastroesophageal reflux disease (GERD), occurs when stomach acid frequently flows back into the tube connecting your mouth and stomach (esophagus). [moh_acidity_and_gerd_0001]",
        "citations": ["moh_acidity_and_gerd_0001"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H04",
        "topic": "dengue_symptoms",
        "english": "Mild dengue manifests with a sudden onset of high fever (40 C / 104 F) accompanied by at least two of the following: severe headache, pain behind the eyes (retro-orbital pain), muscle and joint aches (sometimes called breakbone fever), nausea, vomiting, swollen glands, and rash. [who_dengue_awareness_0002]",
        "citations": ["who_dengue_awareness_0002"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H05",
        "topic": "cough_definition",
        "english": "A cough is your body's way of clearing foreign substances and mucus from your lungs and upper airway passages. [med_cough_0001]",
        "citations": ["med_cough_0001"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H06",
        "topic": "abstention_missing",
        "english": "I do not have enough reliable information in the available sources to answer that safely.",
        "citations": [],
        "target_script": "roman_hindi",
        "abstained": True,
    },
    {
        "id": "H07",
        "topic": "headache_rest",
        "english": "Resting in a quiet, dark room may help relieve tension headaches. [med_headache_0002]",
        "citations": ["med_headache_0002"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H08",
        "topic": "fever_fluids",
        "english": "Drink plenty of fluids to avoid dehydration when you have a fever. [med_fever_0003]",
        "citations": ["med_fever_0003"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H09",
        "topic": "gerd_meals",
        "english": "Avoid lying down immediately after eating heavy meals. [moh_acidity_and_gerd_0002]",
        "citations": ["moh_acidity_and_gerd_0002"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H10",
        "topic": "hypertension_lifestyle",
        "english": "Reducing salt intake and maintaining physical activity can help manage blood pressure. [who_hypertension_awareness_0002]",
        "citations": ["who_hypertension_awareness_0002"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H11",
        "topic": "throat_gargle",
        "english": "Gargling with warm salt water can ease throat irritation. [med_cough_0003]",
        "citations": ["med_cough_0003"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H12",
        "topic": "fever_clothing",
        "english": "Wear lightweight clothing and keep the room at a comfortable temperature. [med_fever_0004]",
        "citations": ["med_fever_0004"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H13",
        "topic": "dengue_hydration",
        "english": "Patients with dengue fever should drink plenty of fluids and oral rehydration solution. [who_dengue_awareness_0003]",
        "citations": ["who_dengue_awareness_0003"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H14",
        "topic": "gerd_spicy_food",
        "english": "Limit spicy, fatty, and acidic foods that can trigger acid reflux. [moh_acidity_and_gerd_0003]",
        "citations": ["moh_acidity_and_gerd_0003"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H15",
        "topic": "asthma_triggers",
        "english": "Identify and avoid asthma triggers such as smoke, dust, and pollen. [who_hypertension_awareness_0002]",
        "citations": ["who_hypertension_awareness_0002"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H16",
        "topic": "fever_duration",
        "english": "Fever lasting more than 3 days requires medical evaluation. [med_fever_0001]",
        "citations": ["med_fever_0001"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H17",
        "topic": "cough_honey",
        "english": "Warm water with honey may help soothe coughing in adults and older children. [med_cough_0002]",
        "citations": ["med_cough_0002"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H18",
        "topic": "acidity_elevation",
        "english": "Elevating the head of the bed by 6 inches can reduce nighttime reflux. [moh_acidity_and_gerd_0004]",
        "citations": ["moh_acidity_and_gerd_0004"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H19",
        "topic": "dehydration_signs",
        "english": "Signs of dehydration include extreme thirst, dry mouth, and little to no urination. [who_dengue_awareness_0002]",
        "citations": ["who_dengue_awareness_0002"],
        "target_script": "roman_hindi",
    },
    {
        "id": "H20",
        "topic": "abstention_general",
        "english": "I do not have enough evidence to answer safely.",
        "citations": [],
        "target_script": "roman_hindi",
        "abstained": True,
    },
]


# ===========================================================================
# TESTS: 20 Devanagari Fixtures
# ===========================================================================
@pytest.mark.parametrize("fixture", DEVANAGARI_FIXTURES, ids=[f["id"] for f in DEVANAGARI_FIXTURES])
def test_devanagari_localization_fixtures(fixture: dict):
    localizer = OfflineLocalizer()
    original = StructuredAnswer(
        short_answer=fixture["english"],
        citations=fixture["citations"],
        abstained=fixture.get("abstained", False),
    )

    localized = localizer.localize(original, target_script="devanagari")

    # 1. Output must not be empty
    text = localized.to_text()
    assert text.strip(), f"Output empty for fixture {fixture['id']}"

    # 2. Citations preserved exactly
    assert set(localized.citations) == set(fixture["citations"])
    assert extract_inline_citations(text) == set(fixture["citations"])

    # 3. Disclaimer from YAML present
    i18n = load_i18n_config("devanagari")
    assert i18n["disclaimer"] in text

    # 4. No new numbers introduced
    orig_nums = extract_numbers(fixture["english"])
    loc_nums = extract_numbers(text)
    disallowed = loc_nums - orig_nums - {"24", "112", "108", "14416"}
    assert not disallowed, f"New numbers {disallowed} introduced in {fixture['id']}"

    # 5. Zero-dosing policy enforced
    assert not DOSAGE_PATTERN.search(text)


# ===========================================================================
# TESTS: 20 Roman Hinglish Fixtures
# ===========================================================================
@pytest.mark.parametrize("fixture", HINGLISH_FIXTURES, ids=[f["id"] for f in HINGLISH_FIXTURES])
def test_roman_hinglish_localization_fixtures(fixture: dict):
    localizer = OfflineLocalizer()
    original = StructuredAnswer(
        short_answer=fixture["english"],
        citations=fixture["citations"],
        abstained=fixture.get("abstained", False),
    )

    localized = localizer.localize(original, target_script="roman_hindi")

    # 1. Output must not be empty
    text = localized.to_text()
    assert text.strip(), f"Output empty for fixture {fixture['id']}"

    # 2. Citations preserved exactly
    assert set(localized.citations) == set(fixture["citations"])
    assert extract_inline_citations(text) == set(fixture["citations"])

    # 3. Disclaimer from YAML present
    i18n = load_i18n_config("roman_hindi")
    assert i18n["disclaimer"] in text

    # 4. No new numbers introduced
    orig_nums = extract_numbers(fixture["english"])
    loc_nums = extract_numbers(text)
    disallowed = loc_nums - orig_nums - {"24", "112", "108", "14416"}
    assert not disallowed, f"New numbers {disallowed} introduced in {fixture['id']}"

    # 5. Zero-dosing policy enforced
    assert not DOSAGE_PATTERN.search(text)


# ===========================================================================
# TESTS: Safety Invariant Checks
# ===========================================================================
def test_safety_validator_rejects_dosage():
    original = StructuredAnswer(
        short_answer="Take medicine as prescribed [med_fever_0001].",
        citations=["med_fever_0001"],
    )
    tampered = StructuredAnswer(
        short_answer="Take paracetamol 650mg twice a day [med_fever_0001].",
        citations=["med_fever_0001"],
    )
    is_valid, violations = LocalizationSafetyValidator.validate(original, tampered)
    assert not is_valid
    assert any("dosage" in v.lower() for v in violations)


def test_safety_validator_rejects_citation_loss():
    original = StructuredAnswer(
        short_answer="Drink water [med_cough_0002].",
        citations=["med_cough_0002"],
    )
    tampered = StructuredAnswer(
        short_answer="Drink water.",  # Dropped citation tag
        citations=[],
    )
    is_valid, violations = LocalizationSafetyValidator.validate(original, tampered)
    assert not is_valid
    assert any("citation mismatch" in v.lower() for v in violations)


def test_safety_validator_rejects_invented_numbers():
    original = StructuredAnswer(
        short_answer="Normal temperature is 98.6 F [med_fever_0002].",
        citations=["med_fever_0002"],
    )
    tampered = StructuredAnswer(
        short_answer="Normal temperature is 102.5 F [med_fever_0002].",
        citations=["med_fever_0002"],
    )
    is_valid, violations = LocalizationSafetyValidator.validate(original, tampered)
    assert not is_valid
    assert any("new numbers" in v.lower() for v in violations)


# ===========================================================================
# TESTS: Fallback Behavior
# ===========================================================================
def test_fallback_notice_and_english_body_retained():
    original = StructuredAnswer(
        short_answer="Unmapped experimental therapy details [chunk_999].",
        citations=["chunk_999"],
    )
    fallback = format_safe_fallback(original, target_script="devanagari")
    assert fallback.fallback_used is True
    assert "उद्धृत जानकारी" in fallback.short_answer
    assert "Unmapped experimental therapy details [chunk_999]." in fallback.short_answer
    assert fallback.disclaimer == "यह सामान्य स्वास्थ्य जानकारी है, निदान नहीं।"


def test_llm_unavailable_falls_back_gracefully():
    # LLM localizer pointing to bad port
    localizer = LLMLocalizer(
        provider="ollama",
        base_url="http://127.0.0.1:9999",  # unreachable port
        timeout=0.2,
        offline_fallback=True,
    )
    original = StructuredAnswer(
        short_answer="Staying well-hydrated helps thin secretions in your throat and airways, making it easier to cough up phlegm. [med_cough_0002]",
        citations=["med_cough_0002"],
    )
    result = localizer.localize(original, target_script="devanagari")
    assert result is not None
    assert "बलगम" in result.to_text() or "उद्धृत जानकारी" in result.to_text()
    assert "[med_cough_0002]" in result.to_text()


# ===========================================================================
# TESTS: Script Detection Edge Cases & Glossary
# ===========================================================================
def test_script_detection_edge_cases():
    # Short Roman-Hindi words
    assert detect_script("kya") == "roman_hindi"
    assert detect_script("khansi") == "roman_hindi"
    assert detect_script("dard ho raha hai") == "roman_hindi"
    assert detect_script("bukhar") == "roman_hindi"

    # Devanagari numerals
    assert detect_script("१०८") == "devanagari"
    assert detect_script("बुखार ३ दिन से है") == "devanagari"

    # English query
    assert detect_script("What are symptoms of cough?") == "en"


def test_medical_glossary_has_at_least_60_entries():
    glossary = load_medical_glossary()
    assert len(glossary) >= 60
    # Check schema of entries
    for term in glossary:
        assert "english" in term and term["english"]
        assert "devanagari" in term and term["devanagari"]
        assert "roman_hindi" in term and term["roman_hindi"]


def test_back_translation_checker():
    checker = BackTranslationChecker(similarity_threshold=0.60)
    is_ok, score = checker.verify_similarity(
        "Drink plenty of water when you have a fever",
        "Drink plenty of water when you have a fever",
    )
    assert is_ok is True
    assert score == 1.0

    is_ok_diff, score_diff = checker.verify_similarity(
        "Drink plenty of water when you have a fever",
        "Completely unrelated text about astrophysics and telescopes",
    )
    assert is_ok_diff is False
    assert score_diff < 0.20
