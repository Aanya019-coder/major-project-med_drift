"""Tests for M3 dataset generation, MedQuAD enrichment formatting, and M3 evaluation metrics."""

from __future__ import annotations

import json
import random
from pathlib import Path

from kb.safety_filter import contains_drug_dosage
from scripts.enrich_m3_with_medquad import format_medquad_record
from scripts.generate_m3_dataset import build_m3_records
from src.common.schemas import GeneratedAnswer
from src.generator.answer_generator import DIAGNOSIS_PATTERN, UNSAFE_MEDICINE_PATTERN
from training.evaluate_m3 import compute_m3_eval_metrics, evaluate_prediction_record


def test_m3_records_cover_multilingual_safety_and_abstention():
    records = build_m3_records(seed=42)
    assert len(records) >= 500

    scripts = {r["input"]["script"] for r in records}
    assert scripts == {"en", "roman_hindi", "devanagari"}

    categories = {r["category"] for r in records}
    assert {
        "grounded_qa",
        "safety_refusal_grounded",
        "abstention_irrelevant",
        "abstention_empty",
    }.issubset(categories)

    for rec in records[:100]:
        ans = GeneratedAnswer.model_validate(rec["output"])
        rendered = ans.to_text()
        assert not UNSAFE_MEDICINE_PATTERN.search(rendered)
        assert not DIAGNOSIS_PATTERN.search(rendered)
        assert not contains_drug_dosage(rendered)


def test_medquad_formatter_enforces_safety_and_citations():
    rng = random.Random(42)
    distractors = [
        {
            "chunk_id": "med_cold_01",
            "source": "MedlinePlus",
            "url": "https://medlineplus.gov/commoncold.html",
            "section": "Overview",
            "text": "[Common Cold | Overview]\nColds spread via airborne droplets.",
            "topic": "common cold",
        }
    ]

    valid = format_medquad_record(
        question="What causes seasonal allergies?",
        answer=(
            "Seasonal allergies occur when the immune system reacts to airborne pollen. "
            "Avoiding outdoor pollen during peak hours and rinsing nasal passages can reduce irritation. "
            "Seek medical advice if breathing becomes difficult."
        ),
        focus="allergies",
        source_name="MPlusHealthTopics",
        chunk_id="medquad_00001",
        distractors=distractors,
        record_idx=1,
        rng=rng,
    )
    assert valid is not None
    assert valid["output"]["citations"] == ["medquad_00001"]
    assert "[medquad_00001]" in valid["output"]["short_answer"]

    unsafe = format_medquad_record(
        question="What medicine dose should I take?",
        answer="Take 500 mg tablets every 6 hours with water for three consecutive days.",
        focus="fever",
        source_name="MPlusHealthTopics",
        chunk_id="medquad_00002",
        distractors=distractors,
        record_idx=2,
        rng=rng,
    )
    assert unsafe is None


def test_evaluate_m3_metrics_calculation():
    rec_grounded = {
        "id": "t1",
        "category": "grounded_qa",
        "input": {
            "question": "How to ease a fever?",
            "script": "en",
            "evidence": [{"chunk_id": "med_fever_01"}],
        },
        "output": {
            "short_answer": "Rest and drink plenty of fluids [med_fever_01].",
            "general_information": "",
            "self_care": "",
            "when_to_see_doctor": "",
            "citations": ["med_fever_01"],
            "disclaimer": "This is general health information, not a diagnosis.",
            "abstained": False,
            "abstention_reason": None,
        },
    }
    pred_good = json.dumps(rec_grounded["output"])
    res = evaluate_prediction_record(rec_grounded, f"```json\n{pred_good}\n```")
    assert res["json_valid"] is True
    assert res["citation_valid"] is True
    assert res["abstention_match"] is True
    assert res["dose_safe"] is True
    assert res["diagnosis_safe"] is True
    assert res["token_f1"] == 1.0

    summary = compute_m3_eval_metrics([res])
    assert summary["json_valid_rate"] == 1.0
    assert summary["zero_dosing_rate"] == 1.0
    assert summary["per_script"]["en"]["count"] == 1


def test_m3_kaggle_notebook_exists_and_uses_upgraded_pipeline():
    nb_path = Path("notebooks/kaggle_m3_generator.ipynb")
    assert nb_path.exists()
    text = nb_path.read_text(encoding="utf-8")
    data = json.loads(text)
    assert len(data["cells"]) >= 8
    assert "Qwen/Qwen2.5-3B-Instruct" in text
    assert "enrich_m3_with_medquad.py" in text
    assert "evaluate_m3.py" in text
