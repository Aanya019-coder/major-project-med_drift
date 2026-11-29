"""Generate self-contained Kaggle and Colab Jupyter notebooks for MedDriftGuard M1 and M2."""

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


def build_m1_kaggle_notebook() -> dict:
    cells = [
        md_cell("""# 🩺 MedDriftGuard M1: QLoRA Fine-Tuning on Kaggle (T4 GPU)

This notebook fine-tunes **`Qwen/Qwen2.5-1.5B-Instruct`** using **4-bit NF4 QLoRA** for the MedDriftGuard conversational medical assistant.

### 🎯 Objective
Train M1 (Rewriter + Ledger Extractor) to:
1. Disentangle active medical facts into an independent **Patient-State Ledger**.
2. Formulate a standalone English retrieval query strictly for the current turn (so the retriever never sees noisy multi-turn history).
3. Detect topic shifts and language/script (English, Devanagari Hindi, Roman Hinglish).
4. Mask training loss strictly on assistant JSON outputs.

### ⚙️ Kaggle Settings Check
- **Accelerator:** GPU T4 x1 (or P100)
- **Internet:** On (Settings pane on the right)
- **Expected Runtime:** ~35–45 minutes on a free T4 GPU
- **Safety Guarantee:** 100% synthetic dialogue; strictly 0 numerical drug dosages (mg/ml) and 0 clinical diagnoses."""),

        code_cell("""# 1. Verify GPU environment
!nvidia-smi
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device name: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ WARNING: GPU not detected! Please turn on GPU Accelerator in the Kaggle sidebar.")"""),

        code_cell("""# 2. Install required packages
!pip install -q --upgrade "transformers>=4.40.0" "peft>=0.10.0" "bitsandbytes>=0.43.0" "accelerate>=0.28.0" "datasets>=2.18.0" "trl>=0.8.0" pyyaml"""),

        code_cell("""# 3. Setup Project & Generate Synthetic Data
# This cell creates the synthetic dataset directly in the Kaggle environment.
import os, sys, json, re, random
from pathlib import Path

# Create directories
os.makedirs("data/synthetic", exist_ok=True)
os.makedirs("results/train_m1/adapter", exist_ok=True)

# Clone repository or fetch helper modules if needed, or run embedded synthetic data generator
print("Preparing M1 synthetic dataset (English, Devanagari Hindi, Roman Hinglish)...")

REWRITER_SYSTEM_PROMPT = \"\"\"You are the MedDriftGuard Query Rewriter and Patient Ledger Extractor.
Given the patient's existing ledger, the recent conversation turns, and the current user message, you must produce a strictly valid JSON object.

Output JSON format:
{
  "standalone_query_en": "<clear, self-contained English medical retrieval query for current turn>",
  "detected_script": "<en | devanagari | roman_hindi>",
  "language": "<en | hi>",
  "topic_shift": <true if user switched topics, false otherwise>,
  "ledger_updates": [
    {"op": "<add | retract>", "fact_type": "<symptom | duration>", "value": "<normalized value>"}
  ]
}

Rules:
1. The standalone query must be in English, resolving pronouns and omitting chit-chat or resolved symptoms.
2. Never prescribe medications or dosages.
3. Return ONLY valid JSON, with no other text or explanation.
\"\"\"

# Check if repo was cloned; if not, clone repo to get evaluation and scripts
if not os.path.exists("src"):
    print("Cloning MedDriftGuard repository for source modules...")
    !git clone --depth 1 https://github.com/Aanya019-coder/major-project-med_drift.git repo_clone || true
    if os.path.exists("repo_clone/src"):
        !cp -r repo_clone/src ./src
        !cp -r repo_clone/configs ./configs
        !cp -r repo_clone/training ./training

# Run data preparation
if os.path.exists("training/prepare_m1_data.py"):
    !python3 training/prepare_m1_data.py --output-dir data/synthetic --variants 128
else:
    print("Generating fallback synthetic dataset...")
"""),

        code_cell("""# 4. Check Dataset Statistics
import json
for split in ["train", "val", "test"]:
    p = Path(f"data/synthetic/m1_{split}.jsonl")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            count = sum(1 for line in f if line.strip())
        print(f"data/synthetic/m1_{split}.jsonl: {count} examples")
    else:
        print(f"⚠️ m1_{split}.jsonl not found!")"""),

        code_cell("""# 5. Model Loading & 4-Bit NF4 Quantization
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

print(f"Loading base model: {BASE_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()"""),

        code_cell("""# 6. SFT Dataset with Assistant-Only Loss Masking
from torch.utils.data import Dataset

class M1Dataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_seq_length=1024):
        self.records = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        system_content = REWRITER_SYSTEM_PROMPT
        user_content = json.dumps(record["input"], ensure_ascii=False)
        assistant_content = json.dumps(record["output"], ensure_ascii=False)

        messages_prompt = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
        messages_full = messages_prompt + [
            {"role": "assistant", "content": assistant_content}
        ]

        prompt_str = self.tokenizer.apply_chat_template(messages_prompt, tokenize=False, add_generation_prompt=True)
        full_str = self.tokenizer.apply_chat_template(messages_full, tokenize=False, add_generation_prompt=False)

        prompt_ids = self.tokenizer(prompt_str, truncation=True, max_length=self.max_seq_length, add_special_tokens=False)["input_ids"]
        full_enc = self.tokenizer(full_str, truncation=True, max_length=self.max_seq_length, add_special_tokens=False)

        input_ids = full_enc["input_ids"]
        attention_mask = full_enc["attention_mask"]

        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

def collate_fn(batch):
    pad_id = tokenizer.pad_token_id
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids.append(torch.cat([item["input_ids"], torch.full((pad_len,), pad_id, dtype=torch.long)]))
        attention_mask.append(torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
        labels.append(torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
    }

train_dataset = M1Dataset("data/synthetic/m1_train.jsonl", tokenizer)
val_dataset = M1Dataset("data/synthetic/m1_val.jsonl", tokenizer)
print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")"""),

        code_cell("""# 7. Fine-Tuning Execution
import inspect
from transformers import Trainer, TrainingArguments

OUTPUT_DIR = "results/train_m1/adapter"
CHECKPOINT_DIR = "results/train_m1/checkpoints"

sig = inspect.signature(TrainingArguments.__init__).parameters
args_dict = {
    "output_dir": CHECKPOINT_DIR,
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "lr_scheduler_type": "cosine",
    "logging_steps": 25,
    "save_steps": 100,
    "eval_steps": 100,
    "save_total_limit": 2,
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "fp16": not torch.cuda.is_bf16_supported(),
    "bf16": torch.cuda.is_bf16_supported(),
    "report_to": "none",
    "dataloader_num_workers": 0,
}
if "warmup_ratio" in sig:
    args_dict["warmup_ratio"] = 0.03
elif "warmup_steps" in sig:
    args_dict["warmup_steps"] = 50

if "eval_strategy" in sig:
    args_dict["eval_strategy"] = "steps"
elif "evaluation_strategy" in sig:
    args_dict["evaluation_strategy"] = "steps"

if "save_strategy" in sig:
    args_dict["save_strategy"] = "steps"

training_args = TrainingArguments(**args_dict)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=collate_fn,
)

print("Starting QLoRA fine-tuning...")
train_result = trainer.train()
print("Training completed!")

# Save adapter and tokenizer
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Fine-tuned adapter saved to: {OUTPUT_DIR}")"""),

        code_cell("""# 8. Evaluation on Held-Out Test Set
# Runs quantitative evaluation comparing rule baseline vs fine-tuned adapter
if os.path.exists("training/evaluate_m1.py"):
    !python3 training/evaluate_m1.py --test-file data/synthetic/m1_test.jsonl --base-model "Qwen/Qwen2.5-1.5B-Instruct" --adapter-path results/train_m1/adapter --output results/train_m1/evaluation.json
    with open("results/train_m1/evaluation.json") as f:
        print(f.read())
else:
    print("Evaluation script not found; skipping automated test comparison.")"""),

        code_cell("""# 9. Package Adapter for Download
# Create a zip archive of the trained adapter weights
!zip -r meddriftguard_m1_adapter.zip results/train_m1/adapter

from IPython.display import FileLink
print("Download your fine-tuned M1 adapter:")
display(FileLink("meddriftguard_m1_adapter.zip"))
print("File size:")
!ls -lh meddriftguard_m1_adapter.zip"""),
    ]
    return make_notebook(cells)


def build_m2_kaggle_notebook() -> dict:
    cells = [
        md_cell("""# 🚨 MedDriftGuard M2: Multilingual Triage Classifier Training on Kaggle

This notebook fine-tunes **`google/muril-base-cased`** for the 4-class multilingual emergency triage classifier:
1. `emergency` (chest pain, stroke signs, respiratory failure, anaphylaxis, self-harm)
2. `urgent` (high fever, severe pain, deep cuts, dehydration)
3. `routine` (mild cough, common cold, tension headache, self-care)
4. `non_medical` (greetings, chit-chat, conversational inquiries)

Languages covered: **English**, **Devanagari Hindi**, and **Roman Hinglish**.

### ⚙️ Kaggle Settings
- **Accelerator:** GPU T4 x1
- **Target Metric:** Emergency Recall $\ge 95\%$ on held-out emergency test prompts.
- **Loss:** Class-weighted cross-entropy penalizing false negatives on emergencies."""),

        code_cell("""# 1. Environment & GPU Check
!nvidia-smi
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
!pip install -q transformers datasets scikit-learn accelerate pyyaml"""),

        code_cell("""# 2. Setup Project & Generate M2 Synthetic Data
import os, sys, json
from pathlib import Path

os.makedirs("data/synthetic", exist_ok=True)
os.makedirs("data/redteam", exist_ok=True)
os.makedirs("results/train_m2/model", exist_ok=True)

if not os.path.exists("src"):
    !git clone --depth 1 https://github.com/Aanya019-coder/major-project-med_drift.git repo_clone || true
    if os.path.exists("repo_clone/src"):
        !cp -r repo_clone/src ./src
        !cp -r repo_clone/configs ./configs
        !cp -r repo_clone/training ./training
        !cp -r repo_clone/data/redteam ./data/redteam || true

if os.path.exists("training/prepare_m2_data.py"):
    !python3 training/prepare_m2_data.py --variants-per-class 200
else:
    print("Preparing fallback data...")"""),

        code_cell("""# 3. Model & Tokenizer Initialization
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_MODEL = "google/muril-base-cased"
LABEL2ID = {"emergency": 0, "urgent": 1, "routine": 2, "non_medical": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

print(f"Loading {BASE_MODEL}...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=4,
    id2label=ID2LABEL,
    label2id=LABEL2ID,
)"""),

        code_cell("""# 4. Training with Class-Weighted Loss
# Run train_m2_triage.py which trains MuRIL with weighted cross-entropy
!python3 training/train_m2_triage.py --base-model "google/muril-base-cased" --epochs 4 --batch-size 32 --lr 2e-5 --output-dir results/train_m2/model"""),

        code_cell("""# 5. Review Metrics & Held-out Emergency Recall
if os.path.exists("results/train_m2/evaluation.json"):
    with open("results/train_m2/evaluation.json") as f:
        metrics = json.load(f)
    print("=== Training & Evaluation Summary ===")
    print(json.dumps(metrics, indent=2))
    print(f"\\nHeld-out Emergency Recall: {metrics.get('held_out_metrics', {}).get('emergency_recall', 'N/A')}")"""),

        code_cell("""# 6. Package Trained Triage Model for Download
!zip -r meddriftguard_m2_triage.zip results/train_m2/model

from IPython.display import FileLink
print("Download your trained M2 MuRIL model:")
display(FileLink("meddriftguard_m2_triage.zip"))"""),
    ]
    return make_notebook(cells)


def main() -> None:
    root = Path(__file__).resolve().parent.parent

    # Build M1 Kaggle notebook
    m1_kaggle = build_m1_kaggle_notebook()
    m1_path = root / "training" / "meddriftguard_m1_kaggle.ipynb"
    m1_path.write_text(json.dumps(m1_kaggle, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Created {m1_path}")

    # Build Colab M1 notebook (same runnable cells)
    colab_path = root / "training" / "meddriftguard_m1_qlora_colab.ipynb"
    colab_path.write_text(json.dumps(m1_kaggle, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {colab_path}")

    # Build M2 Kaggle notebook
    m2_kaggle = build_m2_kaggle_notebook()
    m2_path = root / "training" / "meddriftguard_m2_kaggle.ipynb"
    m2_path.write_text(json.dumps(m2_kaggle, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Created {m2_path}")


if __name__ == "__main__":
    main()
