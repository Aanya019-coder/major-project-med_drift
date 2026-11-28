"""Tests for training pipelines, dataset generators, and Kaggle notebooks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.prepare_m2_data import (
    DOSE_PATTERN,
    DIAGNOSIS_PATTERN,
    LABELS,
    SCRIPTS,
    generate_records,
    prepare_m2_dataset,
    validate_text,
)
from training.train_m2_triage import compute_metrics_dict, LABEL2ID, ID2LABEL
from training.train_m1_qlora import format_chat_messages, load_config as load_m1_config


def test_m2_dataset_generation_and_balance():
    records = generate_records(variants_per_class=10, seed=42)
    assert len(records) > 0

    found_labels = {r["label"] for r in records}
    assert found_labels == set(LABELS)

    found_scripts = {r["script"] for r in records}
    assert found_scripts == set(SCRIPTS)

    for r in records:
        validate_text(r["text"])


def test_m2_safety_filters():
    with pytest.raises(ValueError, match="Dose pattern"):
        validate_text("Take 500mg paracetamol now.")

    with pytest.raises(ValueError, match="Dose pattern"):
        validate_text("Give 5 ml syrup.")

    with pytest.raises(ValueError, match="Diagnosis pattern"):
        validate_text("You have asthma disease.")

    with pytest.raises(ValueError, match="PII pattern"):
        validate_text("Contact doctor at test@hospital.com")


def test_m2_metrics_computation():
    # True labels: emergency=0, urgent=1, routine=2, non_medical=3
    y_true = [0, 0, 0, 1, 2, 3]
    y_pred = [0, 0, 1, 1, 2, 3]  # 1 emergency missed

    metrics = compute_metrics_dict(y_true, y_pred)
    assert metrics["accuracy"] == round(5 / 6, 4)
    assert metrics["emergency_recall"] == round(2 / 3, 4)
    assert "per_class" in metrics
    assert "emergency" in metrics["per_class"]


def test_m1_config_and_formatting():
    cfg = load_m1_config(Path("configs/train_m1.yaml"))
    assert "model" in cfg
    assert "training" in cfg
    assert cfg["model"]["load_in_4bit"] is True

    record = {
        "input": {"ledger": "", "last_turns": [], "user_msg": "I have headache"},
        "output": {
            "standalone_query_en": "headache",
            "detected_script": "en",
            "language": "en",
            "topic_shift": False,
            "ledger_updates": [],
        },
    }
    messages = format_chat_messages(record)
    assert len(messages) == 3
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[2]["role"] == "assistant"
    assert "headache" in messages[1]["content"]


def test_kaggle_notebooks_exist_and_are_valid():
    m1_nb = Path("training/meddriftguard_m1_kaggle.ipynb")
    m2_nb = Path("training/meddriftguard_m2_kaggle.ipynb")
    colab_nb = Path("training/meddriftguard_m1_qlora_colab.ipynb")

    for nb_path in (m1_nb, m2_nb, colab_nb):
        assert nb_path.exists(), f"Notebook {nb_path} missing"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert "cells" in data
        assert len(data["cells"]) >= 5
        # Verify GPU or setup instructions exist
        text_content = " ".join("".join(c["source"]) for c in data["cells"])
        assert "nvidia-smi" in text_content
