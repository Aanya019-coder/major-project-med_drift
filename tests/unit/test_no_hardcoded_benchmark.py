"""Test to enforce that Streamlit benchmark page and README contain no hardcoded or fabricated drift numbers."""

from __future__ import annotations

import json
from pathlib import Path
import re
import pytest


def test_metrics_json_exists_and_valid():
    """Verify results/*/metrics.json exists and adheres to schema."""
    results_dir = Path("results")
    assert results_dir.is_dir(), "results/ directory missing"

    metrics_files = list(results_dir.glob("*/metrics.json"))
    assert len(metrics_files) > 0, "No metrics.json found under results/*/"

    # Check drift_mini_001 specifically if present
    target_file = Path("results/drift_mini_001/metrics.json")
    if not target_file.is_file():
        target_file = metrics_files[0]

    with target_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    required_keys = [
        "b1_recall_overall",
        "b2_recall_overall",
        "b3_recall_overall",
        "b1_leak_overall",
        "b2_leak_overall",
        "b3_leak_overall",
        "triage_recall_overall",
        "unsupported_claim_rate",
        "turn_depth_breakdown",
    ]
    for key in required_keys:
        assert key in data, f"Missing required benchmark key '{key}' in {target_file}"

    assert len(data["turn_depth_breakdown"]) >= 5, "Should have at least 5 turn depths evaluated"


def test_streamlit_app_has_no_hardcoded_drift_curves():
    """Verify src/ui/streamlit_app.py loads benchmark data dynamically without hardcoded curves."""
    app_path = Path("src/ui/streamlit_app.py")
    assert app_path.is_file(), "src/ui/streamlit_app.py missing"

    content = app_path.read_text(encoding="utf-8")

    # Hardcoded placeholder tokens that must NOT appear
    forbidden_tokens = [
        "B0: No Retrieval (Plain LLM)",
        "5% → 40%",
        "1% → 4%",
        "+35% Hallucination Spike",
    ]
    for token in forbidden_tokens:
        assert token not in content, f"Hardcoded benchmark placeholder token '{token}' found in {app_path}"

    # Must contain dynamic loader function and call
    assert "_load_benchmark_data" in content, "Streamlit app must define dynamic benchmark loader"
    assert "metrics.get(" in content, "Streamlit app must read metrics dynamically from loaded json"


def test_readme_matches_metrics_json():
    """Verify README.md contains only empirical numbers matching results/*/metrics.json."""
    readme_path = Path("README.md")
    assert readme_path.is_file(), "README.md missing"
    readme_content = readme_path.read_text(encoding="utf-8")

    # Hardcoded placeholder tokens that must NOT appear
    forbidden_tokens = [
        "B0: Plain LLM (No RAG)",
        "40.0% (Drift Spike)",
        "4.0% (Controlled & Flat)",
    ]
    for token in forbidden_tokens:
        assert token not in readme_content, f"Hardcoded placeholder token '{token}' found in README.md"

    # Find metrics file
    metrics_file = Path("results/drift_mini_001/metrics.json")
    if not metrics_file.is_file():
        metrics_file = list(Path("results").glob("*/metrics.json"))[0]

    with metrics_file.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    # Verify key empirical numbers in README match metrics.json
    b1_rec = f"{metrics['b1_recall_overall']['mean']:.4f}"
    b3_rec = f"{metrics['b3_recall_overall']['mean']:.4f}"
    b1_leak = f"{metrics['b1_leak_overall']['mean']:.4f}"
    b3_leak = f"{metrics['b3_leak_overall']['mean']:.4f}"

    assert b1_rec in readme_content, f"B1 overall recall {b1_rec} from metrics.json not found in README"
    assert b3_rec in readme_content, f"B3 overall recall {b3_rec} from metrics.json not found in README"
    assert b1_leak in readme_content, f"B1 overall leak {b1_leak} from metrics.json not found in README"
    assert b3_leak in readme_content, f"B3 overall leak {b3_leak} from metrics.json not found in README"
