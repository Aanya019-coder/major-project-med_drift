"""QLoRA fine-tuning script for MedDriftGuard M3 (Conversational Clinical Generator).

Fine-tunes Qwen2.5-1.5B-Instruct using 4-bit NF4 QLoRA on real multi-topic
clinical conversational data grounded in MedlinePlus, WHO, CDC, and MoHFW evidence.
Strictly masks training loss on assistant JSON outputs.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from src.generator.prompt_templates import GENERATOR_SYSTEM_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_m3_generator")


def load_dataset_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_chat_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    """Format an M3 data record into ChatML messages."""
    return [
        {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(record["input"], ensure_ascii=False)},
        {"role": "assistant", "content": json.dumps(record["output"], ensure_ascii=False)},
    ]


class M3GenerationDataset:
    """PyTorch Dataset that tokenizes conversations with assistant-only loss masking."""

    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_seq_length: int = 1536):
        import torch

        self.records = records
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.torch = torch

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

        full_encoded = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_seq_length,
            padding=False,
            add_special_tokens=False,
        )

        input_ids = full_encoded["input_ids"]
        attention_mask = full_encoded["attention_mask"]

        labels = [-100] * len(input_ids)
        prompt_len = min(len(prompt_ids), len(input_ids))
        for i in range(prompt_len, len(input_ids)):
            labels[i] = input_ids[i]

        return {
            "input_ids": self.torch.tensor(input_ids, dtype=self.torch.long),
            "attention_mask": self.torch.tensor(attention_mask, dtype=self.torch.long),
            "labels": self.torch.tensor(labels, dtype=self.torch.long),
        }


def pad_collate_fn(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    import torch

    max_len = max(item["input_ids"].size(0) for item in batch)

    batch_input_ids = []
    batch_attention_mask = []
    batch_labels = []

    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_len = max_len - seq_len

        input_ids = torch.cat(
            [item["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)]
        )
        attention_mask = torch.cat(
            [item["attention_mask"], torch.zeros((pad_len,), dtype=torch.long)]
        )
        labels = torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])

        batch_input_ids.append(input_ids)
        batch_attention_mask.append(attention_mask)
        batch_labels.append(labels)

    return {
        "input_ids": torch.stack(batch_input_ids),
        "attention_mask": torch.stack(batch_attention_mask),
        "labels": torch.stack(batch_labels),
    }


def train_m3(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    data_dir: Path = Path("data/synthetic"),
    output_dir: Path = Path("results/train_m3/adapter"),
    epochs: int = 3,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    max_seq_length: int = 1536,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
) -> None:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    logger.info("Starting M3 Generator QLoRA fine-tuning...")
    logger.info(f"Base model: {model_name}")

    train_path = data_dir / "m3_train.jsonl"
    val_path = data_dir / "m3_val.jsonl"

    train_records = load_dataset_records(train_path)
    val_records = load_dataset_records(val_path)
    logger.info(f"Loaded {len(train_records)} train, {len(val_records)} validation records.")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_dataset = M3GenerationDataset(train_records, tokenizer, max_seq_length)
    val_dataset = M3GenerationDataset(val_records, tokenizer, max_seq_length)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    output_dir.mkdir(parents=True, exist_ok=True)

    sig = inspect.signature(TrainingArguments.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "report_to": "none",
    }
    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in sig:
        kwargs["evaluation_strategy"] = "epoch"
    if "warmup_ratio" in sig:
        kwargs["warmup_ratio"] = 0.05
    elif "warmup_steps" in sig:
        kwargs["warmup_steps"] = 10

    training_args = TrainingArguments(**kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda batch: pad_collate_fn(batch, tokenizer.pad_token_id),
    )

    logger.info("Executing M3 training loop...")
    train_result = trainer.train()

    eval_metrics = trainer.evaluate()
    logger.info(f"Evaluation metrics: {eval_metrics}")

    logger.info(f"Saving fine-tuned M3 adapter to {output_dir}...")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    eval_path = output_dir.parent / "evaluation.json"
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "train_loss": train_result.training_loss,
                "eval_loss": eval_metrics.get("eval_loss"),
                "eval_perplexity": math.exp(eval_metrics.get("eval_loss", 0.0)),
                "num_train_records": len(train_records),
                "num_val_records": len(val_records),
                "model_name": model_name,
            },
            f,
            indent=2,
        )

    logger.info("M3 training and adapter export complete!")


if __name__ == "__main__":
    train_m3()
