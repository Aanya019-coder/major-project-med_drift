"""QLoRA fine-tuning script for MedDriftGuard M1 (Rewriter + Ledger Extractor).

Fine-tunes Qwen2.5-1.5B-Instruct (or 3B-Instruct) using 4-bit NF4 QLoRA on synthetic
multi-turn medical conversation turns in English, Devanagari Hindi, and Roman Hinglish.

Key Design Decisions:
- 4-bit NF4 quantization with double quantization and bfloat16/float16 compute.
- LoRA adapters on all linear projection layers (q, k, v, o, gate, up, down).
- Strict loss masking: gradients and loss computed ONLY on the assistant's JSON output tokens.
- Validation loss monitoring and checkpointing.
- Saves adapter weights and model card to results/train_m1/adapter.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path for direct invocations or Kaggle notebooks
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.rewriter.prompt_templates import REWRITER_SYSTEM_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_m1_qlora")


def load_config(config_path: Path) -> dict[str, Any]:
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def load_dataset_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_chat_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    """Format an M1 data record into ChatML messages."""
    return [
        {"role": "system", "content": REWRITER_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(record["input"], ensure_ascii=False)},
        {"role": "assistant", "content": json.dumps(record["output"], ensure_ascii=False)},
    ]


class M1ConversationDataset:
    """PyTorch Dataset that tokenizes conversations with assistant-only loss masking."""

    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_seq_length: int = 1024):
        import torch

        self.records = records
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.torch = torch

        # Identify assistant start/end tokens or delimiter in ChatML
        # In Qwen ChatML: <|im_start|>assistant\n ... <|im_end|>
        self.assistant_header_tokens = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        messages = format_chat_messages(record)

        prompt_messages = messages[:-1]
        full_messages = messages

        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        full_text = self.tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        prompt_ids = self.tokenizer(
            prompt_text,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=False,
        )["input_ids"]

        full_tokenized = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=False,
        )

        input_ids = full_tokenized["input_ids"]
        attention_mask = full_tokenized["attention_mask"]

        # Mask prompt tokens with -100 so loss is computed solely on the assistant response
        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]

        return {
            "input_ids": self.torch.tensor(input_ids, dtype=self.torch.long),
            "attention_mask": self.torch.tensor(attention_mask, dtype=self.torch.long),
            "labels": self.torch.tensor(labels, dtype=self.torch.long),
        }


def collate_fn(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    import torch

    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids_batch = []
    attention_mask_batch = []
    labels_batch = []

    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids_batch.append(
            torch.cat([item["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        )
        attention_mask_batch.append(
            torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
        )
        labels_batch.append(
            torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        )

    return {
        "input_ids": torch.stack(input_ids_batch),
        "attention_mask": torch.stack(attention_mask_batch),
        "labels": torch.stack(labels_batch),
    }


def write_model_card(output_dir: Path, base_model: str, metrics: dict[str, Any]) -> None:
    readme_path = output_dir / "README.md"
    card = f"""---
license: apache-2.0
base_model: {base_model}
tags:
  - medical-rag
  - qlora
  - multilingual
  - de-identification
  - hindi
  - hinglish
---

# MedDriftGuard M1 Rewriter & Ledger Extractor (QLoRA Adapter)

Fine-tuned adapter for **MedDriftGuard**, designed to decouple conversational state from retrieval queries.

## Architecture
- **Base Model:** `{base_model}`
- **Quantization:** 4-bit NormalFloat (NF4) with double quantization
- **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **LoRA Parameters:** r=16, alpha=32, dropout=0.05
- **Loss Masking:** Supervised fine-tuning loss masked strictly to assistant JSON tokens

## Task
Given:
1. `ledger`: active patient facts
2. `last_turns`: recent conversation turns
3. `user_msg`: latest user message (in English, Devanagari Hindi, or Roman Hinglish)

Outputs strictly validated JSON:
```json
{{
  "standalone_query_en": "...",
  "detected_script": "...",
  "language": "...",
  "topic_shift": false,
  "ledger_updates": [
    {{"op": "add", "fact_type": "symptom", "value": "..."}}
  ]
}}
```

## Safety Guarantees
- Strictly 0 numerical medication doses (mg, ml, etc.) in training data
- No clinical diagnosis generation
- Trained exclusively on synthetic behavioral dialogue data
"""
    readme_path.write_text(card, encoding="utf-8")


def train_m1(
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    train_file: Path = Path("data/synthetic/m1_train.jsonl"),
    val_file: Path = Path("data/synthetic/m1_val.jsonl"),
    output_dir: Path = Path("results/train_m1/adapter"),
    epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    max_seq_length: int = 1024,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: list[str] | None = None,
    load_in_4bit: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    if target_modules is None:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    logger.info("Initializing M1 training pipeline...")
    logger.info(f"Base model: {base_model}")
    logger.info(f"Train file: {train_file} | Val file: {val_file}")
    logger.info(f"Output directory: {output_dir}")

    train_records = load_dataset_records(train_file)
    val_records = load_dataset_records(val_file)
    logger.info(f"Loaded {len(train_records)} train records and {len(val_records)} val records.")

    if dry_run:
        logger.info("Dry-run requested: skipping model load and GPU training.")
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics = {"status": "dry_run_success", "train_examples": len(train_records), "val_examples": len(val_records)}
        write_model_card(output_dir, base_model, metrics)
        return metrics

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    bnb_config = None
    if load_in_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": compute_dtype,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"

    logger.info("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)

    if load_in_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_dataset = M1ConversationDataset(train_records, tokenizer, max_seq_length=max_seq_length)
    val_dataset = M1ConversationDataset(val_records, tokenizer, max_seq_length=max_seq_length)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir.parent / "checkpoints"

    import inspect

    sig = inspect.signature(TrainingArguments.__init__).parameters
    train_args_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "logging_steps": 25,
        "save_steps": 100,
        "eval_steps": 100,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "fp16": (compute_dtype == torch.float16 and torch.cuda.is_available()),
        "bf16": (compute_dtype == torch.bfloat16 and torch.cuda.is_available()),
        "report_to": "none",
        "dataloader_num_workers": 0,
    }
    if "warmup_ratio" in sig:
        train_args_kwargs["warmup_ratio"] = 0.03
    elif "warmup_steps" in sig:
        train_args_kwargs["warmup_steps"] = 50

    if "eval_strategy" in sig:
        train_args_kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in sig:
        train_args_kwargs["evaluation_strategy"] = "steps"

    if "save_strategy" in sig:
        train_args_kwargs["save_strategy"] = "steps"

    training_args = TrainingArguments(**train_args_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda batch: collate_fn(batch, tokenizer.pad_token_id),
    )

    logger.info("Starting training loop...")
    train_result = trainer.train()

    logger.info(f"Saving fine-tuned adapter to {output_dir}...")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    eval_metrics = trainer.evaluate()
    metrics = {
        "train_runtime_seconds": train_result.metrics.get("train_runtime", 0),
        "train_samples_per_second": train_result.metrics.get("train_samples_per_second", 0),
        "final_train_loss": train_result.metrics.get("train_loss", 0),
        "final_eval_loss": eval_metrics.get("eval_loss", 0),
    }

    metrics_path = output_dir.parent / "train_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    write_model_card(output_dir, base_model, metrics)

    logger.info(f"M1 fine-tuning completed successfully! Metrics: {metrics}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train_m1.yaml"))
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/train_m1/adapter"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset and logic without GPU")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})

    base_model = args.base_model or model_cfg.get("base_model", "Qwen/Qwen2.5-1.5B-Instruct")
    train_file = args.train_file or Path(data_cfg.get("train_file", "data/synthetic/m1_train.jsonl"))
    val_file = args.val_file or Path(data_cfg.get("val_file", "data/synthetic/m1_val.jsonl"))
    epochs = args.epochs or train_cfg.get("epochs", 3)
    batch_size = args.batch_size or train_cfg.get("batch_size", 4)
    lr = args.lr or train_cfg.get("learning_rate", 2e-4)
    max_seq_len = args.max_seq_length or train_cfg.get("max_seq_length", 1024)
    lora_r = model_cfg.get("lora_r", 16)
    lora_alpha = model_cfg.get("lora_alpha", 32)
    lora_dropout = model_cfg.get("lora_dropout", 0.05)
    target_modules = model_cfg.get("target_modules", None)
    load_in_4bit = model_cfg.get("load_in_4bit", True)

    train_m1(
        base_model=base_model,
        train_file=train_file,
        val_file=val_file,
        output_dir=args.output_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        max_seq_length=max_seq_len,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        load_in_4bit=load_in_4bit,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
