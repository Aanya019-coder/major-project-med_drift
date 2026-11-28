# MedDriftGuard Model Training

This directory contains data preparation, fine-tuning scripts, and 1-click Kaggle/Colab notebooks for MedDriftGuard's specialized neural components:

1. **M1: QLoRA Rewriter & Patient-State Ledger Extractor** (`Qwen/Qwen2.5-1.5B-Instruct` with 4-bit NF4 QLoRA)
2. **M2: Multilingual Triage Classifier** (`google/muril-base-cased` sequence classifier with class-weighted loss)

---

## 🚀 Fast Track: Train on Free Kaggle GPU (T4)

You can train both models completely for free on Kaggle using the included self-contained notebooks:

| Model | Notebook File | Base Model | Est. Runtime (T4) | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M1 Rewriter + Ledger** | [`meddriftguard_m1_kaggle.ipynb`](file:///Users/aanyachaudhary/Downloads/MedDriftGuard-master/training/meddriftguard_m1_kaggle.ipynb) | `Qwen/Qwen2.5-1.5B-Instruct` | ~35–45 min | `meddriftguard_m1_adapter.zip` |
| **M2 Triage Gate** | [`meddriftguard_m2_kaggle.ipynb`](file:///Users/aanyachaudhary/Downloads/MedDriftGuard-master/training/meddriftguard_m2_kaggle.ipynb) | `google/muril-base-cased` | ~15–20 min | `meddriftguard_m2_triage.zip` |

👉 **Complete Step-by-Step Guide:** See [docs/kaggle_training_guide.md](file:///Users/aanyachaudhary/Downloads/MedDriftGuard-master/docs/kaggle_training_guide.md).

---

## 📁 Directory Structure

```
training/
├── prepare_m1_data.py               # Generates synthetic M1 dialogue dataset (3,516 train, 708 val, 768 test)
├── prepare_m2_data.py               # Generates synthetic 4-class triage dataset & extracts held-out emergencies
├── train_m1_qlora.py                # Standalone M1 QLoRA fine-tuning script
├── train_m2_triage.py               # Standalone M2 MuRIL sequence classifier training script
├── evaluate_m1.py                   # Quantitative evaluation comparing rule baseline vs prompted vs fine-tuned
├── export_m1.py                     # Merges LoRA adapter weights with base model for serving
├── meddriftguard_m1_kaggle.ipynb    # 1-click self-contained Kaggle notebook for M1
├── meddriftguard_m1_qlora_colab.ipynb # 1-click Google Colab notebook for M1
└── meddriftguard_m2_kaggle.ipynb    # 1-click self-contained Kaggle notebook for M2
```

---

## 🛠️ CLI Usage (Local / Server with GPU)

### 1. Data Preparation
```bash
# Generate M1 dataset (English, Devanagari Hindi, Roman Hinglish)
python3 training/prepare_m1_data.py --output-dir data/synthetic --variants 128

# Generate M2 dataset & held-out emergency set
python3 training/prepare_m2_data.py --output-dir data/synthetic --redteam-dir data/redteam
```

### 2. Fine-Tuning M1 (QLoRA)
```bash
python3 training/train_m1_qlora.py \
  --base-model "Qwen/Qwen2.5-1.5B-Instruct" \
  --train-file data/synthetic/m1_train.jsonl \
  --val-file data/synthetic/m1_val.jsonl \
  --output-dir results/train_m1/adapter \
  --epochs 3 \
  --batch-size 4
```

### 3. Evaluating M1
```bash
python3 training/evaluate_m1.py \
  --test-file data/synthetic/m1_test.jsonl \
  --base-model "Qwen/Qwen2.5-1.5B-Instruct" \
  --adapter-path results/train_m1/adapter \
  --output results/train_m1/evaluation.json
```

### 4. Merging & Exporting M1
```bash
python3 training/export_m1.py \
  --base-model "Qwen/Qwen2.5-1.5B-Instruct" \
  --adapter-path results/train_m1/adapter \
  --output-dir results/train_m1/merged_model
```

### 5. Fine-Tuning M2 (MuRIL Triage)
```bash
python3 training/train_m2_triage.py \
  --base-model "google/muril-base-cased" \
  --train-file data/synthetic/m2_train.jsonl \
  --val-file data/synthetic/m2_val.jsonl \
  --held-out-file data/redteam/held_out_emergency.jsonl \
  --output-dir results/train_m2/model \
  --epochs 4 \
  --batch-size 32
```

---

## 🔒 Safety Invariants
- **Strictly Zero Numerical Drug Dosages:** Training texts are regex-filtered against `DOSE_PATTERN` (`mg`, `ml`, `tablets/day`). Any violation raises an immediate assertion error.
- **Zero Diagnostic Declarations:** Data generators strictly forbid asserting clinical diagnoses (`DIAGNOSIS_PATTERN`).
- **No PII:** Pure synthetic template-based dialogue.
- **Held-Out Integrity:** Evaluation files in `data/redteam/` are never trained on.
