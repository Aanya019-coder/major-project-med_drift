"""Fine-tuning script for MedDriftGuard M2 (Multilingual Triage Classifier).

Trains google/muril-base-cased on 4-class triage classification:
- emergency (red flags)
- urgent (timely medical care)
- routine (mild symptoms & self-care)
- non_medical (greetings & chit-chat)

Key Design Decisions:
- Class-weighted CrossEntropyLoss ensuring high emergency recall (target >= 0.95).
- Evaluates per-class precision, recall, and F1 on validation split.
- Explicitly tests held-out emergency prompts (data/redteam/held_out_emergency.jsonl).
- Saves trained model, tokenizer, and evaluation metrics to results/train_m2/.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_m2_triage")

LABEL2ID = {
    "emergency": 0,
    "urgent": 1,
    "routine": 2,
    "non_medical": 3,
}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}


def load_config(config_path: Path) -> dict[str, Any]:
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def load_records(path: Path) -> list[dict[str, Any]]:
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class TriageDataset:
    """PyTorch Dataset for text classification."""

    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_seq_length: int = 128):
        import torch

        self.torch = torch
        self.records = records
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        text = record["text"]
        label_str = record.get("label", record.get("expected_triage", "routine"))
        label_id = LABEL2ID.get(label_str, 2)

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": self.torch.tensor(label_id, dtype=self.torch.long),
        }


def compute_metrics_dict(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Compute per-class precision, recall, F1, and emergency recall."""
    num_classes = len(LABEL2ID)
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes

    for true, pred in zip(y_true, y_pred):
        if true == pred:
            tp[true] += 1
        else:
            fp[pred] += 1
            fn[true] += 1

    per_class = {}
    precisions = []
    recalls = []
    f1s = []

    for name, idx in LABEL2ID.items():
        prec = tp[idx] / (tp[idx] + fp[idx]) if (tp[idx] + fp[idx]) > 0 else 0.0
        rec = tp[idx] / (tp[idx] + fn[idx]) if (tp[idx] + fn[idx]) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": tp[idx] + fn[idx],
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    accuracy = sum(tp) / len(y_true) if y_true else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(sum(precisions) / num_classes, 4),
        "macro_recall": round(sum(recalls) / num_classes, 4),
        "macro_f1": round(sum(f1s) / num_classes, 4),
        "emergency_recall": per_class["emergency"]["recall"],
        "per_class": per_class,
    }


def train_m2(
    base_model: str = "google/muril-base-cased",
    train_file: Path = Path("data/synthetic/m2_train.jsonl"),
    val_file: Path = Path("data/synthetic/m2_val.jsonl"),
    held_out_emergency_file: Path = Path("data/redteam/held_out_emergency.jsonl"),
    output_dir: Path = Path("results/train_m2/model"),
    epochs: int = 4,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    max_seq_length: int = 128,
    class_weighted_loss: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    logger.info("Initializing M2 Triage training...")
    logger.info(f"Base model: {base_model}")
    logger.info(f"Train: {train_file} | Val: {val_file} | Held-out: {held_out_emergency_file}")

    train_records = load_records(train_file)
    val_records = load_records(val_file)
    heldout_records = load_records(held_out_emergency_file)
    logger.info(f"Loaded {len(train_records)} train, {len(val_records)} val, {len(heldout_records)} held-out.")

    if dry_run:
        logger.info("Dry-run requested: skipping model load and GPU training.")
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics = {
            "status": "dry_run_success",
            "train_examples": len(train_records),
            "val_examples": len(val_records),
            "held_out_examples": len(heldout_records),
        }
        (output_dir.parent / "evaluation.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        return metrics

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.to(device)

    train_dataset = TriageDataset(train_records, tokenizer, max_seq_length=max_seq_length)
    val_dataset = TriageDataset(val_records, tokenizer, max_seq_length=max_seq_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Class weighting to prioritize emergency recall
    if class_weighted_loss:
        label_counts = Counter(r.get("label", "routine") for r in train_records)
        total_samples = len(train_records)
        weights = []
        for name, idx in sorted(LABEL2ID.items(), key=lambda x: x[1]):
            count = max(label_counts.get(name, 1), 1)
            # Give emergency extra penalty weight (x2.5) to enforce zero missed emergencies
            factor = 2.5 if name == "emergency" else 1.0
            weights.append(factor * (total_samples / (len(LABEL2ID) * count)))
        class_weights = torch.tensor(weights, dtype=torch.float, device=device)
        logger.info(f"Loss class weights: {dict(zip(LABEL2ID.keys(), [round(w.item(), 2) for w in class_weights]))}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.05), num_training_steps=total_steps)

    logger.info("Beginning training loop...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / max(len(train_loader), 1)

        # Validation pass
        model.eval()
        val_preds: list[int] = []
        val_trues: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                preds = torch.argmax(logits, dim=-1).cpu().tolist()
                val_preds.extend(preds)
                val_trues.extend(labels.cpu().tolist())

        val_metrics = compute_metrics_dict(val_trues, val_preds)
        logger.info(
            f"Epoch {epoch}/{epochs} - Train Loss: {avg_train_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Macro F1: {val_metrics['macro_f1']:.4f} | "
            f"Emergency Recall: {val_metrics['emergency_recall']:.4f}"
        )

    # Save model and tokenizer
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving fine-tuned M2 model to {output_dir}...")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Evaluate on held-out emergency test set
    held_out_metrics = {}
    if heldout_records:
        heldout_dataset = TriageDataset(heldout_records, tokenizer, max_seq_length=max_seq_length)
        heldout_loader = DataLoader(heldout_dataset, batch_size=batch_size, shuffle=False)
        model.eval()
        h_preds: list[int] = []
        h_trues: list[int] = []
        with torch.no_grad():
            for batch in heldout_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                preds = torch.argmax(logits, dim=-1).cpu().tolist()
                h_preds.extend(preds)
                h_trues.extend(labels.cpu().tolist())
        held_out_metrics = compute_metrics_dict(h_trues, h_preds)
        logger.info(f"Held-out Emergency Set Recall: {held_out_metrics['emergency_recall']:.4f}")

    final_report = {
        "base_model": base_model,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "val_metrics": val_metrics,
        "held_out_metrics": held_out_metrics,
    }

    eval_output = output_dir.parent / "evaluation.json"
    eval_output.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    logger.info(f"Evaluation report saved to {eval_output}")
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train_m2.yaml"))
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--held-out-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/train_m2/model"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset and logic without training")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})

    base_model = args.base_model or model_cfg.get("base_model", "google/muril-base-cased")
    train_file = args.train_file or Path(data_cfg.get("train_file", "data/synthetic/m2_train.jsonl"))
    val_file = args.val_file or Path(data_cfg.get("val_file", "data/synthetic/m2_val.jsonl"))
    held_out_file = args.held_out_file or Path(data_cfg.get("held_out_emergency_file", "data/redteam/held_out_emergency.jsonl"))
    output_dir = args.output_dir
    epochs = args.epochs or train_cfg.get("epochs", 4)
    batch_size = args.batch_size or train_cfg.get("batch_size", 32)
    lr = args.lr or train_cfg.get("learning_rate", 2e-5)
    max_seq_len = model_cfg.get("max_seq_length", 128)
    class_weighted_loss = train_cfg.get("class_weighted_loss", True)

    train_m2(
        base_model=base_model,
        train_file=train_file,
        val_file=val_file,
        held_out_emergency_file=held_out_file,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        max_seq_length=max_seq_len,
        class_weighted_loss=class_weighted_loss,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
