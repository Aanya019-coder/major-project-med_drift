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
        md_cell("""# 🩺 MedDriftGuard M3: Conversational Clinical Generator on Kaggle (T4 GPU)

This notebook fine-tunes **`Qwen/Qwen2.5-1.5B-Instruct`** using **4-bit NF4 QLoRA** to train **M3: The Evidence-Bound Clinical Conversation Generator**.

### 🎯 Objective
Train M3 to:
1. Synthesize multi-paragraph, evidence-bound clinical answers across 4 disclosure sections:
   - `short_answer`: Direct clinical response with citations `[chunk_id]`
   - `general_information`: Condition definition & pathology with citations `[chunk_id]`
   - `self_care`: Evidence-based home management & hydration with citations `[chunk_id]`
   - `when_to_see_doctor`: Crucial clinical warning signs & milestones with citations `[chunk_id]`
2. Strictly enforce zero-dosing (no mg/ml dosing schedules) and zero-diagnosis invariants.
3. Ground answers exclusively in real public health evidence (MedlinePlus, WHO, CDC, MoHFW).

### ⚙️ Kaggle Settings Check
- **Accelerator:** GPU T4 x1 (or P100)
- **Internet:** On (Settings pane on the right)
- **Expected Runtime:** ~20–30 minutes on a free T4 GPU"""),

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
    print("⚠️ WARNING: No GPU detected! Please enable GPU in Kaggle Notebook Settings (right pane).")"""),

        code_cell("""# 2. Install Required Dependencies
!pip install -q --upgrade pip
!pip install -q transformers peft bitsandbytes accelerate datasets pydantic pyyaml sentencepiece protobuf"""),

        code_cell("""# 3. Clone Repository & Setup Directories
import os
import sys
from pathlib import Path

os.makedirs("data/synthetic", exist_ok=True)
os.makedirs("results/train_m3/adapter", exist_ok=True)

print("Fetching latest repository code...")
!rm -rf repo_clone
!git clone --depth 1 https://github.com/Aanya019-coder/major-project-med_drift.git repo_clone
if os.path.exists("repo_clone/src"):
    !cp -rf repo_clone/src ./src
    !cp -rf repo_clone/kb ./kb
    !cp -rf repo_clone/data ./data
    !cp -rf repo_clone/training ./training
    !cp -rf repo_clone/scripts ./scripts

if not os.path.exists("data/synthetic/m3_train.jsonl") and os.path.exists("scripts/generate_m3_dataset.py"):
    !PYTHONPATH=. python3 scripts/generate_m3_dataset.py"""),

        code_cell("""# 4. Check Dataset Statistics
import json
for split in ["train", "val"]:
    p = Path(f"data/synthetic/m3_{split}.jsonl")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            count = sum(1 for line in f if line.strip())
        print(f"data/synthetic/m3_{split}.jsonl: {count} examples")
    else:
        print(f"⚠️ m3_{split}.jsonl not found!")"""),

        code_cell("""# 5. Model Loading & 4-Bit NF4 Quantization
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

print(f"Loading base model: {BASE_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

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
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()"""),

        code_cell("""# 6. Execute M3 Training with Assistant Loss Masking
import inspect
from transformers import Trainer, TrainingArguments
from training.train_m3_generator import M3GenerationDataset, load_dataset_records, collate_fn

train_records = load_dataset_records(Path("data/synthetic/m3_train.jsonl"))
val_records = load_dataset_records(Path("data/synthetic/m3_val.jsonl"))

train_ds = M3GenerationDataset(train_records, tokenizer, max_seq_length=1024)
val_ds = M3GenerationDataset(val_records, tokenizer, max_seq_length=1024)

sig = inspect.signature(TrainingArguments.__init__).parameters
args_kwargs = {
    "output_dir": "results/train_m3/adapter",
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "learning_rate": 2e-4,
    "logging_steps": 5,
    "save_strategy": "epoch",
    "save_total_limit": 1,
    "fp16": not torch.cuda.is_bf16_supported(),
    "bf16": torch.cuda.is_bf16_supported(),
    "report_to": "none",
}
if "eval_strategy" in sig:
    args_kwargs["eval_strategy"] = "epoch"
elif "evaluation_strategy" in sig:
    args_kwargs["evaluation_strategy"] = "epoch"
if "warmup_ratio" in sig:
    args_kwargs["warmup_ratio"] = 0.05
elif "warmup_steps" in sig:
    args_kwargs["warmup_steps"] = 5

training_args = TrainingArguments(**args_kwargs)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=lambda b: collate_fn(b, tokenizer.pad_token_id),
)

print("Starting training loop...")
train_result = trainer.train()
print("Training completed successfully!")"""),

        code_cell("""# 7. Save and Package Trained M3 Adapter
import zipfile
import math

output_dir = Path("results/train_m3/adapter")
output_dir.mkdir(parents=True, exist_ok=True)

model.save_pretrained(str(output_dir))
tokenizer.save_pretrained(str(output_dir))

eval_metrics = trainer.evaluate()
eval_loss = eval_metrics.get("eval_loss", 0.0)

eval_summary = {
    "train_loss": float(train_result.training_loss),
    "eval_loss": float(eval_loss),
    "eval_perplexity": float(math.exp(eval_loss)),
    "num_train_records": len(train_records),
    "num_val_records": len(val_records),
    "model_name": BASE_MODEL,
}
with open("results/train_m3/evaluation.json", "w", encoding="utf-8") as f:
    json.dump(eval_summary, f, indent=2)

print("Evaluation Summary:")
print(json.dumps(eval_summary, indent=2))

zip_path = Path("results/train_m3/meddriftguard_m3_adapter.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file_path in output_dir.glob("*"):
        if file_path.is_file():
            zipf.write(file_path, arcname=file_path.name)
    zipf.write("results/train_m3/evaluation.json", arcname="evaluation.json")

print(f"✅ Packaged M3 adapter zip: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")"""),

        code_cell("""# 8. Interactive Verification Test
from src.generator.prompt_templates import GENERATOR_SYSTEM_PROMPT

sample_prompt = tokenizer.apply_chat_template(
    [
        {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(val_records[0]["input"], ensure_ascii=False)},
    ],
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(sample_prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=400, temperature=0.2, do_sample=True)

response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print("Generated Sample Clinical Answer:")
print(response)""")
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
