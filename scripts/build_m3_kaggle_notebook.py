"""Build self-contained Kaggle Jupyter notebook for MedDriftGuard M3 (Clinical Conversation Generator)."""

from __future__ import annotations

import json
from pathlib import Path


def make_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12",
            },
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().split("\n")],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().split("\n")],
    }


def build_m3_kaggle_notebook() -> dict:
    cells = [
        md_cell("""# 🩺 MedDriftGuard M3 v2: Upgraded Conversational Clinical Generator (Qwen2.5-3B + MedQuAD + Multilingual)

This notebook fine-tunes **`Qwen/Qwen2.5-3B-Instruct`** using **4-bit NF4 QLoRA (r=32, alpha=64)** with **Cosine LR + NEFTune** on:
1. **Multilingual & Drift-Resistant Clinical Records** across **35 health domains** in **English, Roman Hinglish, and Devanagari Hindi**, including resolved-symptom drift distractors and multi-turn history.
2. **Real Public-Health Corpus (`lavita/MedQuAD`)**: Filtered NIH / MedlinePlus / CDC Q&A pairs enforced strictly against zero-dosing and zero-diagnosis invariants.
3. **Explicit Safety & Abstention Training**: Refusal on medication dosing/diagnosis questions + safe abstention on missing or irrelevant evidence.

### 📊 Evaluation Suite (`training/evaluate_m3.py`)
Evaluates held-out `m3_test.jsonl` for:
- JSON Schema Validity Rate
- Inline Citation Fidelity Rate
- Abstention Accuracy
- Zero-Dosing & Zero-Diagnosis Compliance (100% enforced)
- Lexical Token F1 across English, Hinglish, and Devanagari Hindi"""),

        code_cell("""# 1. GPU & Environment Verification
import os
import sys
import torch

print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
else:
    print("⚠️ WARNING: No GPU detected! Enable GPU in Kaggle Notebook Settings.")"""),

        code_cell("""# 2. Install Required Dependencies
!pip install -q --upgrade pip
!pip install -q transformers peft bitsandbytes accelerate datasets pydantic pyyaml sentencepiece protobuf"""),

        code_cell("""# 3. Clone Repository & Build Clean Workspace
import os
from pathlib import Path

os.makedirs("data/synthetic", exist_ok=True)
os.makedirs("results/train_m3/adapter", exist_ok=True)

print("Fetching latest repository code...")
!rm -rf repo_clone
!git clone --depth 1 https://github.com/Aanya019-coder/major-project-med_drift.git repo_clone
for folder in ["src", "kb", "data", "training", "scripts", "configs"]:
    if os.path.exists(f"repo_clone/{folder}"):
        !cp -rf repo_clone/{folder} ./{folder}
!rm -rf repo_clone

# Regenerate base multilingual dataset & enrich with real MedQuAD clinical Q&A
!PYTHONPATH=. python3 scripts/generate_m3_dataset.py
!PYTHONPATH=. python3 scripts/enrich_m3_with_medquad.py --max-medquad 800"""),

        code_cell("""# 4. Inspect Final Training / Validation / Test Splits
import json
for name, p_str in [
    ("train_enriched", "data/synthetic/m3_train_enriched.jsonl"),
    ("train_base", "data/synthetic/m3_train.jsonl"),
    ("val", "data/synthetic/m3_val.jsonl"),
    ("test", "data/synthetic/m3_test.jsonl"),
]:
    p = Path(p_str)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            count = sum(1 for line in f if line.strip())
        print(f"{name}: {p_str} -> {count} examples")"""),

        code_cell("""# 5. Execute Upgraded M3 QLoRA Fine-Tuning (Qwen2.5-3B-Instruct, r=32, Cosine LR, NEFTune)
from pathlib import Path
from training.train_m3_generator import train_m3

train_path = Path("data/synthetic/m3_train_enriched.jsonl")
if not train_path.exists():
    train_path = Path("data/synthetic/m3_train.jsonl")

summary = train_m3(
    model_name="Qwen/Qwen2.5-3B-Instruct",
    train_file=train_path,
    val_file=Path("data/synthetic/m3_val.jsonl"),
    output_dir=Path("results/train_m3/adapter"),
    epochs=3,
    batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=1.5e-4,
    max_seq_length=1024,
    lora_r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    neftune_noise_alpha=5.0,
)
print("Training Summary:")
print(json.dumps(summary, indent=2))"""),

        code_cell("""# 6. Quantitative Evaluation on Held-Out Test Set (EN + Hinglish + Hindi + Safety/Abstention)
!PYTHONPATH=. python3 training/evaluate_m3.py \\
    --base-model "Qwen/Qwen2.5-3B-Instruct" \\
    --adapter-path "results/train_m3/adapter" \\
    --test-file "data/synthetic/m3_test.jsonl" \\
    --output-metrics "results/train_m3/test_evaluation.json" \\
    --output-samples "results/train_m3/sample_predictions.json"

with open("results/train_m3/test_evaluation.json", "r", encoding="utf-8") as f:
    print("Held-Out Test Metrics:")
    print(f.read())"""),

        code_cell("""# 7. Package Trained M3 Adapter & Reports into Clean Zip
import zipfile
from pathlib import Path

output_dir = Path("results/train_m3/adapter")
zip_path = Path("results/train_m3/meddriftguard_m3_adapter.zip")

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file_path in output_dir.glob("*"):
        if file_path.is_file():
            zipf.write(file_path, arcname=file_path.name)
    for extra in ["evaluation.json", "test_evaluation.json", "sample_predictions.json"]:
        ep = Path("results/train_m3") / extra
        if ep.exists():
            zipf.write(ep, arcname=extra)

print(f"✅ Packaged M3 adapter zip: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")"""),

        code_cell("""# 8. Preview Sample Multilingual Predictions
import json
samples_path = Path("results/train_m3/sample_predictions.json")
if samples_path.exists():
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    for s in samples[:4]:
        print(f"--- [{s['script']} | {s['category']}] Q: {s['question']} ---")
        print("Metrics:", s["metrics"])
        print(json.dumps(s["prediction"], indent=2, ensure_ascii=False)[:600])
        print()"""),
    ]

    return make_notebook(cells)


def main():
    nb = build_m3_kaggle_notebook()
    out_path = Path("notebooks/kaggle_m3_generator.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Saved Kaggle M3 notebook to {out_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
