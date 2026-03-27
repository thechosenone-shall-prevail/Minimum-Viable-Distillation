import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Row:
    prompt: str
    response: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare SFT train/val JSONL files from teacher_outputs.json"
    )
    parser.add_argument(
        "--input",
        default="data/teacher_outputs.json",
        help="Path to teacher output JSON list",
    )
    parser.add_argument(
        "--out_dir",
        default="data/sft",
        help="Output directory for budgeted SFT files",
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[100, 500],
        help="Budget sizes to materialize",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="Validation split ratio (0 to 0.5 recommended)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle rows before slicing budgets and splitting",
    )
    return parser.parse_args()


def load_rows(path: str) -> List[Dict[str, object]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list.")
    return data


def clean_rows(raw_rows: List[Dict[str, object]]) -> List[Row]:
    cleaned: List[Row] = []
    seen = set()

    for item in raw_rows:
        prompt = str(item.get("prompt") or "").strip()
        response = str(item.get("response") or "").strip()
        ok = bool(item.get("ok", bool(response)))
        if not ok or not prompt or not response:
            continue

        key = (prompt, response)
        if key in seen:
            continue
        seen.add(key)

        cleaned.append(Row(prompt=prompt, response=response))

    return cleaned


def to_text(row: Row) -> str:
    # Simple instruction format that works across base/instruct models.
    return (
        "### Instruction:\n"
        f"{row.prompt}\n\n"
        "### Response:\n"
        f"{row.response}"
    )


def write_jsonl(path: str, rows: List[Row]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            record = {
                "prompt": row.prompt,
                "response": row.response,
                "text": to_text(row),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")
    if not (0 <= args.val_ratio < 1):
        raise ValueError("--val_ratio must be in [0, 1).")

    raw_rows = load_rows(args.input)
    rows = clean_rows(raw_rows)
    print(f"Loaded rows      : {len(raw_rows)}")
    print(f"Usable rows      : {len(rows)}")

    if not rows:
        raise RuntimeError("No usable rows found after filtering.")

    rng = random.Random(args.seed)
    if args.shuffle:
        rng.shuffle(rows)

    budgets = sorted(set(args.budgets))
    for budget in budgets:
        if budget <= 0:
            print(f"Skipping invalid budget: {budget}")
            continue
        if budget > len(rows):
            print(
                f"Skipping budget {budget}: only {len(rows)} usable rows available."
            )
            continue

        subset = list(rows[:budget])
        if args.shuffle:
            rng.shuffle(subset)

        val_count = int(round(len(subset) * args.val_ratio))
        val_count = min(max(val_count, 1), len(subset) - 1) if len(subset) > 1 else 0
        train_count = len(subset) - val_count

        train_rows = subset[:train_count]
        val_rows = subset[train_count:]

        budget_dir = os.path.join(args.out_dir, f"budget_{budget}")
        train_path = os.path.join(budget_dir, "train.jsonl")
        val_path = os.path.join(budget_dir, "val.jsonl")
        meta_path = os.path.join(budget_dir, "meta.json")

        write_jsonl(train_path, train_rows)
        write_jsonl(val_path, val_rows)

        meta = {
            "input": args.input,
            "budget": budget,
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "val_ratio": args.val_ratio,
            "shuffle": bool(args.shuffle),
            "seed": args.seed,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(
            f"Budget {budget}: train={len(train_rows)} val={len(val_rows)} "
            f"-> {budget_dir}"
        )


if __name__ == "__main__":
    main()
