"""QLoRA fine-tuning script for MedDriftGuard M3 (Conversational Clinical Generator).

Fine-tunes Qwen2.5-3B-Instruct using 4-bit NF4 QLoRA on multilingual, drift-resistant
clinical conversational data grounded in MedlinePlus, WHO, CDC, MoHFW, and filtered
MedQuAD public-health passages. Strictly masks training loss on assistant JSON outputs.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_seq_length: int = 1280):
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

        prompt_text = self.tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        full_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        prompt_ids = self.tokenizer(
            prompt_text,
            truncation=True,
            max_length=self.max_seq_length - 64,
            add_special_tokens=False,
        )["input_ids"]

        assistant_text = messages[-1]["content"] + (self.tokenizer.eos_token or "<|im_end|>")
        assistant_ids = self.tokenizer(
            assistant_text,
            truncation=True,
            max_length=self.max_seq_length - len(prompt_ids),
            add_special_tokens=False,
        )["input_ids"]

        # Check exact alignment when untruncated
        full_encoded = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_seq_length,
            padding=False,
            add_special_tokens=False,
        )

        if len(full_encoded["input_ids"]) < self.max_seq_length and len(prompt_ids) < len(full_encoded["input_ids"]) - 8:
            input_ids = full_encoded["input_ids"]
            attention_mask = full_encoded["attention_mask"]
            prompt_len = len(prompt_ids)
        else:
            # Guarantee both prompt and assistant output tokens fit without empty labels
            input_ids = prompt_ids + assistant_ids
            attention_mask = [1] * len(input_ids)
            prompt_len = len(prompt_ids)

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


def train_m3(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    train_file: Path = Path("data/synthetic/m3_train.jsonl"),
    val_file: Path = Path("data/synthetic/m3_val.jsonl"),
    output_dir: Path = Path("results/train_m3/adapter"),
    epochs: int = 3,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 1.5e-4,
    max_seq_length: int = 1280,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    neftune_noise_alpha: float = 5.0,
) -> dict[str, Any]:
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
    logger.info(f"Base model: {model_name} | LoRA r={lora_r}, alpha={lora_alpha}")

    train_records = load_dataset_records(train_file)
    val_records = load_dataset_records(val_file)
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
        "gradient_checkpointing": True,
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "report_to": "none",
    }
    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in sig:
        kwargs["evaluation_strategy"] = "epoch"
    if "lr_scheduler_type" in sig:
        kwargs["lr_scheduler_type"] = "cosine"
    if "warmup_ratio" in sig:
        kwargs["warmup_ratio"] = 0.06
    elif "warmup_steps" in sig:
        kwargs["warmup_steps"] = 10
    if "neftune_noise_alpha" in sig and neftune_noise_alpha > 0:
        kwargs["neftune_noise_alpha"] = neftune_noise_alpha

    training_args = TrainingArguments(**kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda batch: collate_fn(batch, tokenizer.pad_token_id),
    )

    logger.info("Executing M3 training loop...")
    train_result = trainer.train()

    eval_metrics = trainer.evaluate()
    logger.info(f"Evaluation metrics: {eval_metrics}")

    logger.info(f"Saving fine-tuned M3 adapter to {output_dir}...")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    eval_loss = float(eval_metrics.get("eval_loss", 0.0))
    summary = {
        "train_loss": float(train_result.training_loss),
        "eval_loss": eval_loss,
        "eval_perplexity": float(math.exp(min(eval_loss, 20.0))),
        "num_train_records": len(train_records),
        "num_val_records": len(val_records),
        "model_name": model_name,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "epochs": epochs,
    }
    eval_path = output_dir.parent / "evaluation.json"
    eval_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("M3 training and adapter export complete!")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--train-file", type=Path, default=Path("data/synthetic/m3_train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/synthetic/m3_val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/train_m3/adapter"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-seq-length", type=int, default=1280)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    args = parser.parse_args()

    train_m3(
        model_name=args.base_model,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_seq_length=args.max_seq_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )


if __name__ == "__main__":
    main()
