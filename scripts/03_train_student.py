import argparse
import importlib.util
import os
from typing import Dict, Optional

import torch
from datasets import load_dataset

# Work around broken torchvision builds in some local setups.
# For text-only CausalLM fine-tuning we do not need torchvision.
_ORIGINAL_FIND_SPEC = importlib.util.find_spec


def _patched_find_spec(name, package=None):
    if name == "torchvision" or name.startswith("torchvision."):
        return None
    return _ORIGINAL_FIND_SPEC(name, package)


importlib.util.find_spec = _patched_find_spec

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train child model with QLoRA on prepared SFT JSONL."
    )
    parser.add_argument(
        "--model_name_or_path",
        required=True,
        help="HF model id or local model path for child model (e.g. TinyLlama 1.1B).",
    )
    parser.add_argument(
        "--train_file",
        required=True,
        help="Path to train.jsonl from scripts/02_prepare_sft_data.py",
    )
    parser.add_argument(
        "--val_file",
        default="",
        help="Optional path to val.jsonl from scripts/02_prepare_sft_data.py",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/student_lora",
        help="Output directory for adapters/checkpoints",
    )
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank",
    )
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        help="Target module names for LoRA injection",
    )
    return parser.parse_args()


def resolve_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:
            return torch.bfloat16
        return torch.float16
    return torch.float32


def build_model_and_tokenizer(args: argparse.Namespace):
    dtype = resolve_dtype()
    use_4bit = torch.cuda.is_available()

    quant_config: Optional[BitsAndBytesConfig] = None
    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        quantization_config=quant_config,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=args.target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def load_sft_datasets(train_file: str, val_file: str):
    data_files: Dict[str, str] = {"train": train_file}
    if val_file and os.path.exists(val_file):
        data_files["validation"] = val_file

    dataset = load_dataset("json", data_files=data_files)
    return dataset


def tokenize_dataset(dataset, tokenizer, max_length: int):
    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )
    return tokenized


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.train_file):
        raise FileNotFoundError(f"Train file not found: {args.train_file}")
    if args.val_file and not os.path.exists(args.val_file):
        raise FileNotFoundError(f"Val file not found: {args.val_file}")

    print("Loading model and tokenizer...")
    model, tokenizer = build_model_and_tokenizer(args)

    print("Loading dataset...")
    dataset = load_sft_datasets(args.train_file, args.val_file)
    tokenized = tokenize_dataset(dataset, tokenizer, args.max_length)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    has_eval = "validation" in tokenized
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_strategy="steps" if has_eval else "no",
        save_strategy="steps",
        save_total_limit=2,
        fp16=torch.cuda.is_available() and resolve_dtype() == torch.float16,
        bf16=torch.cuda.is_available() and resolve_dtype() == torch.bfloat16,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"] if has_eval else None,
        data_collator=data_collator,
    )

    print("Starting training...")
    trainer.train()

    print("Saving adapter and tokenizer...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Done. Output saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
