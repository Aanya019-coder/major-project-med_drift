# 🎓 Kaggle GPU Training Guide for MedDriftGuard

This guide walks you through training the **M1 QLoRA Rewriter** and **M2 MuRIL Triage Classifier** models using **Kaggle's free GPU instances (T4 x1)**.

---

## 📋 Overview of Models

| Component | Model Identifier | Base Architecture | Kaggle Hardware | Typical Training Time |
| :--- | :--- | :--- | :--- | :--- |
| **M1: Rewriter & Ledger Extractor** | `Qwen/Qwen2.5-1.5B-Instruct` | 4-bit NF4 QLoRA (r=16, alpha=32) | GPU T4 x1 (16GB VRAM) | ~35 to 45 minutes |
| **M2: Multilingual Triage Gate** | `google/muril-base-cased` | 4-class Sequence Classifier | GPU T4 x1 (16GB VRAM) | ~15 to 20 minutes |

---

## 🚀 How to Train M1 on Kaggle (Step-by-Step)

### Step 1: Create a Kaggle Account and Notebook
1. Go to [kaggle.com](https://www.kaggle.com) and log in.
2. In the left navigation bar, click **`+ Create`** ➔ **`New Notebook`**.

### Step 2: Configure Environment Settings
In the right-hand **Notebook Settings** panel:
1. **Accelerator**: Select **`GPU T4 x1`** (or `GPU P100`).
2. **Internet**: Toggle to **`On`** (required to download base model weights from Hugging Face).
3. **Language**: `Python`.

### Step 3: Upload the M1 Notebook
1. In the Kaggle notebook menu, click **`File`** ➔ **`Import Notebook`**.
2. Upload [`training/meddriftguard_m1_kaggle.ipynb`](file:///Users/aanyachaudhary/Downloads/MedDriftGuard-master/training/meddriftguard_m1_kaggle.ipynb) from your computer.

### Step 4: Run All Cells
1. Click **`Run All`** (or press `Shift + Enter` through each cell).
2. The notebook will:
   - Check GPU availability with `nvidia-smi`.
   - Install `transformers`, `peft`, `bitsandbytes`, `accelerate`, and `trl`.
   - Generate the multilingual synthetic dataset (3,516 train, 708 val, 768 test).
   - Load `Qwen2.5-1.5B-Instruct` in 4-bit NF4 and attach LoRA adapters to all projection layers.
   - Train for 3 epochs with cosine learning rate decay and loss masked only on assistant JSON tokens.
   - Run validation and evaluate on the test split.
   - Package the resulting adapter weights into `meddriftguard_m1_adapter.zip`.

### Step 5: Download the Adapter
1. At the bottom of the notebook, click the generated **`FileLink("meddriftguard_m1_adapter.zip")`** to download your weights.
2. Alternatively, open the **`Output`** section on the right sidebar and download `meddriftguard_m1_adapter.zip`.

---

## 🚨 How to Train M2 (MuRIL Triage Gate) on Kaggle

1. Repeat Steps 1 & 2 above (GPU T4, Internet On).
2. Upload [`training/meddriftguard_m2_kaggle.ipynb`](file:///Users/aanyachaudhary/Downloads/MedDriftGuard-master/training/meddriftguard_m2_kaggle.ipynb).
3. Click **`Run All`**.
4. The notebook trains `google/muril-base-cased` with class-weighted cross-entropy loss, ensuring emergency recall $\ge 95\%$.
5. Download the trained model archive `meddriftguard_m2_triage.zip`.

---

## 💻 Using Your Trained Weights Locally in MedDriftGuard

### 1. Using the M1 Adapter
Unzip the downloaded archive into your project directory:
```bash
unzip meddriftguard_m1_adapter.zip -d results/train_m1/
```
The adapter will be located at `results/train_m1/adapter/`.

To run evaluation comparing the fine-tuned adapter against the rule baseline:
```bash
python3 training/evaluate_m1.py \
  --test-file data/synthetic/m1_test.jsonl \
  --base-model "Qwen/Qwen2.5-1.5B-Instruct" \
  --adapter-path results/train_m1/adapter \
  --output results/train_m1/evaluation.json
```

To merge the adapter into a standalone model for fast serving:
```bash
python3 training/export_m1.py \
  --base-model "Qwen/Qwen2.5-1.5B-Instruct" \
  --adapter-path results/train_m1/adapter \
  --output-dir results/train_m1/merged_model
```

### 2. Using the M2 Triage Model
Unzip the downloaded archive:
```bash
unzip meddriftguard_m2_triage.zip -d results/train_m2/
```
The model will be located at `results/train_m2/model/`.

The triage gate in `src/triage/triage_gate.py` (`MurilTriageClassifier`) will automatically pick up and use the trained weights when `results/train_m2/model` is present.
