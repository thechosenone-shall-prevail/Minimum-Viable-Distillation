import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


@dataclass
class EvalRow:
    prompt: str
    reference: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate baseline vs LoRA adapters on held-out prompts."
    )
    parser.add_argument(
        "--base_model",
        required=True,
        help="Base model path/id (e.g., models/TinyLlama-1.1B-Chat-v1.0)",
    )
    parser.add_argument(
        "--eval_file",
        default="data/sft/budget_500/val.jsonl",
        help="JSONL with prompt/response fields (reference uses response)",
    )
    parser.add_argument(
        "--adapters",
        nargs="*",
        default=[],
        help="Adapter specs in name=path form, e.g. budget100=outputs/student_lora_budget100",
    )
    parser.add_argument("--max_samples", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument(
        "--out_dir",
        default="outputs/eval_compare",
        help="Directory to store predictions and summary tables",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for any randomized ops",
    )
    return parser.parse_args()


def resolve_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:
            return torch.bfloat16
        return torch.float16
    return torch.float32


def load_eval_rows(path: str, max_samples: int) -> List[EvalRow]:
    rows: List[EvalRow] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompt = str(item.get("prompt") or "").strip()
            reference = str(item.get("response") or "").strip()
            if not prompt or not reference:
                continue
            rows.append(EvalRow(prompt=prompt, reference=reference))
            if len(rows) >= max_samples:
                break
    return rows


def parse_adapter_specs(specs: List[str]) -> List[Tuple[str, str]]:
    parsed: List[Tuple[str, str]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(
                f"Invalid adapter spec: {spec}. Use name=path format."
            )
        name, path = spec.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"Invalid adapter spec: {spec}.")
        parsed.append((name, path))
    return parsed


def normalize_tokens(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def token_f1(pred: str, ref: str) -> float:
    pred_tokens = normalize_tokens(pred)
    ref_tokens = normalize_tokens(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    common = sum((pred_counts & ref_counts).values())
    if common == 0:
        return 0.0
    precision = common / max(1, len(pred_tokens))
    recall = common / max(1, len(ref_tokens))
    return 2 * precision * recall / (precision + recall)


def lcs_len(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    # Memory-efficient DP for longest common subsequence.
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        curr = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def rouge_l_f1(pred: str, ref: str) -> float:
    p_tokens = normalize_tokens(pred)
    r_tokens = normalize_tokens(ref)
    if not p_tokens or not r_tokens:
        return 0.0
    lcs = lcs_len(p_tokens, r_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(p_tokens)
    recall = lcs / len(r_tokens)
    return 2 * precision * recall / (precision + recall)


def build_prompt_text(tokenizer, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"### Instruction:\n{prompt}\n\n### Response:\n"


def load_model_and_tokenizer(
    base_model: str,
    adapter_path: str = "",
):
    dtype = resolve_dtype()
    quant_config = None
    if torch.cuda.is_available():
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant_config,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int) -> Tuple[str, float]:
    prompt_text = build_prompt_text(tokenizer, prompt)
    inputs = tokenizer(prompt_text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    latency = time.perf_counter() - start
    generated = outputs[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, latency


def evaluate_variant(
    name: str,
    base_model: str,
    rows: List[EvalRow],
    max_new_tokens: int,
    adapter_path: str = "",
) -> Dict[str, object]:
    print(f"\nEvaluating variant: {name}")
    model, tokenizer = load_model_and_tokenizer(base_model, adapter_path=adapter_path)

    predictions = []
    rouge_scores = []
    token_f1_scores = []
    latencies = []

    for idx, row in enumerate(rows, start=1):
        pred, latency = generate_answer(model, tokenizer, row.prompt, max_new_tokens)
        r = rouge_l_f1(pred, row.reference)
        f1 = token_f1(pred, row.reference)

        predictions.append(
            {
                "idx": idx,
                "prompt": row.prompt,
                "reference": row.reference,
                "prediction": pred,
                "rouge_l_f1": r,
                "token_f1": f1,
                "latency_sec": latency,
            }
        )
        rouge_scores.append(r)
        token_f1_scores.append(f1)
        latencies.append(latency)

        if idx % 10 == 0 or idx == len(rows):
            print(f"  {name}: {idx}/{len(rows)}")

    summary = {
        "variant": name,
        "samples": len(rows),
        "avg_rouge_l_f1": sum(rouge_scores) / max(1, len(rouge_scores)),
        "avg_token_f1": sum(token_f1_scores) / max(1, len(token_f1_scores)),
        "avg_latency_sec": sum(latencies) / max(1, len(latencies)),
        "avg_prediction_chars": (
            sum(len(p["prediction"]) for p in predictions) / max(1, len(predictions))
        ),
        "avg_reference_chars": (
            sum(len(p["reference"]) for p in predictions) / max(1, len(predictions))
        ),
    }

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"summary": summary, "predictions": predictions}


def save_jsonl(path: str, rows: List[Dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_summary_csv(path: str, summaries: List[Dict[str, object]]) -> None:
    fieldnames = [
        "variant",
        "samples",
        "avg_rouge_l_f1",
        "avg_token_f1",
        "avg_latency_sec",
        "avg_prediction_chars",
        "avg_reference_chars",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    if not os.path.exists(args.eval_file):
        raise FileNotFoundError(f"Eval file not found: {args.eval_file}")

    rows = load_eval_rows(args.eval_file, args.max_samples)
    if not rows:
        raise RuntimeError("No valid eval rows found.")
    print(f"Loaded eval rows: {len(rows)} from {args.eval_file}")

    variants: List[Tuple[str, str]] = [("baseline", "")]
    variants.extend(parse_adapter_specs(args.adapters))

    all_summaries = []
    for name, adapter_path in variants:
        if adapter_path and not os.path.exists(adapter_path):
            raise FileNotFoundError(f"Adapter path not found: {adapter_path}")

        result = evaluate_variant(
            name=name,
            base_model=args.base_model,
            rows=rows,
            max_new_tokens=args.max_new_tokens,
            adapter_path=adapter_path,
        )
        summary = result["summary"]
        predictions = result["predictions"]

        all_summaries.append(summary)
        pred_path = os.path.join(args.out_dir, f"predictions_{name}.jsonl")
        save_jsonl(pred_path, predictions)
        print(f"Saved predictions: {pred_path}")

    summary_json = os.path.join(args.out_dir, "summary.json")
    summary_csv = os.path.join(args.out_dir, "summary.csv")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    save_summary_csv(summary_csv, all_summaries)

    print(f"\nSaved summary JSON: {summary_json}")
    print(f"Saved summary CSV : {summary_csv}")
    print("\nDone.")


if __name__ == "__main__":
    main()
