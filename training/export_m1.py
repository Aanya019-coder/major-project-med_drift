"""Merge and export fine-tuned M1 QLoRA adapter into a standalone model.

Merges LoRA adapter weights with the base model and saves the consolidated model
for fast local inference or conversion to GGUF/Ollama.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("export_m1")


def merge_and_export(
    base_model: str,
    adapter_path: Path,
    output_dir: Path,
    torch_dtype: str = "bfloat16",
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(torch_dtype, torch.float16)

    logger.info(f"Loading tokenizer from {adapter_path} or {base_model}...")
    tokenizer_source = str(adapter_path) if adapter_path.exists() else base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)

    logger.info(f"Loading base model {base_model} in {torch_dtype}...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=True,
    )

    logger.info(f"Loading LoRA adapter from {adapter_path}...")
    peft_model = PeftModel.from_pretrained(base, str(adapter_path))

    logger.info("Merging LoRA adapter weights into base model...")
    merged_model = peft_model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving merged standalone model to {output_dir}...")
    merged_model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Export completed successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=Path("results/train_m1/adapter"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/train_m1/merged_model"))
    parser.add_argument("--torch-dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()

    merge_and_export(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        torch_dtype=args.torch_dtype,
    )


if __name__ == "__main__":
    main()
