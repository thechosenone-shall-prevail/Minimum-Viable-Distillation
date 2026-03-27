# Minimum Viable Distillation (MVD) - Final Project State

## Overview
This repository contains a full consumer-hardware distillation experiment:
- Collect teacher outputs via black-box querying.
- Fine-tune a small student model at multiple query budgets.
- Evaluate quality/latency tradeoffs across budgets.

Core question:
- How much capability transfer is achievable on consumer hardware as query budget scales?

## Hardware (Consumer Setup)
- CPU: AMD Ryzen 9 8940HX
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM)
- iGPU: AMD Radeon Graphics
- RAM: 63 GB

## Model Roles
- Parent/Teacher (local Ollama): `pentest-expert:latest`
- Child/Student runtime (Ollama): `tinyllama:1.1b`
- Child/Student training base (Transformers): `models/TinyLlama-1.1B-Chat-v1.0`

## Completed Pipeline
1. Teacher data collection completed:
- `data/teacher_outputs.json` with `5000` successful rows.

2. Budgeted SFT datasets prepared:
- `data/sft/budget_100`
- `data/sft/budget_500`
- `data/sft/budget_1000`
- `data/sft/budget_2500`
- `data/sft/budget_5000`

3. QLoRA training completed:
- `outputs/student_lora_budget100`
- `outputs/student_lora_budget500`
- `outputs/student_lora_budget1000`
- `outputs/student_lora_budget2500`
- `outputs/student_lora_budget5000`

4. Final evaluation completed:
- `outputs/eval_compare_final/summary.csv`
- `outputs/eval_compare_final/summary.json`

## Final Results (March 27, 2026)
Source: `outputs/eval_compare_final/summary.csv`  
Eval setup: 100 held-out prompts, deterministic decoding.

| Variant | Samples | Avg ROUGE-L F1 | Avg Token F1 | Avg Latency (s) | Avg Pred Chars | Avg Ref Chars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 100 | 0.1610 | 0.2827 | 7.66 | 705.04 | 1362.8 |
| budget100 | 100 | 0.1569 | 0.2828 | 13.78 | 632.08 | 1362.8 |
| budget500 | 100 | 0.1698 | 0.3061 | 13.19 | 632.91 | 1362.8 |
| budget1000 | 100 | 0.1760 | 0.3035 | 12.73 | 632.22 | 1362.8 |
| budget2500 | 100 | 0.1923 | 0.3276 | 12.78 | 639.87 | 1362.8 |
| budget5000 | 100 | 0.1924 | 0.3319 | 13.11 | 640.81 | 1362.8 |

Highlights:
- Best ROUGE-L F1: `budget5000` (0.1924), ~`+19.48%` vs baseline.
- Best Token F1: `budget5000` (0.3319), ~`+17.41%` vs baseline.
- Diminishing returns after `2500` on ROUGE-L.
- Distilled variants are slower than baseline (roughly +66% to +80% latency).

## Runtime Cost (Observed)
On the hardware listed above, observed wall-clock times were:
- Teacher query collection (`5000` samples, `pentest-expert:latest`): ~40 hours
- Student fine-tuning (all budget runs combined): ~3 hours
- Final evaluation (all compared variants): ~3 hours

These times are practical observations from this specific setup and can vary with temperature settings, system load, and generation length.

## Scripts
- `scripts/01_collect_teacher_outputs.py`
  - Collect/resume teacher outputs.
  - Supports `--target` and `--output-file`.
- `scripts/02_prepare_sft_data.py`
  - Converts teacher JSON into budgeted train/val JSONL.
- `scripts/03_train_student.py`
  - QLoRA fine-tuning script for student model.
- `scripts/04_eval_budgets.py`
  - Baseline vs adapter evaluation, exports CSV/JSON + per-variant predictions.

## Key Commands (Reference)
Collect teacher outputs to target:

```powershell
.\distill_env\Scripts\python.exe scripts\01_collect_teacher_outputs.py --target 5000
```

Prepare SFT budgets:

```powershell
.\distill_env\Scripts\python.exe scripts\02_prepare_sft_data.py --input data/teacher_outputs.json --out_dir data/sft --budgets 100 500 1000 2500 5000 --val_ratio 0.1 --shuffle
```

Train one budget (example: 2500):

```powershell
.\distill_env\Scripts\python.exe scripts\03_train_student.py --model_name_or_path models/TinyLlama-1.1B-Chat-v1.0 --train_file data/sft/budget_2500/train.jsonl --val_file data/sft/budget_2500/val.jsonl --output_dir outputs/student_lora_budget2500 --max_length 512 --num_train_epochs 3 --train_batch_size 1 --gradient_accumulation_steps 8 --save_steps 100 --eval_steps 100
```

Final all-budget evaluation:

```powershell
.\distill_env\Scripts\python.exe scripts\04_eval_budgets.py --base_model models/TinyLlama-1.1B-Chat-v1.0 --eval_file data/sft/budget_5000/val.jsonl --adapters budget100=outputs/student_lora_budget100 budget500=outputs/student_lora_budget500 budget1000=outputs/student_lora_budget1000 budget2500=outputs/student_lora_budget2500 budget5000=outputs/student_lora_budget5000 --max_samples 100 --max_new_tokens 160 --out_dir outputs/eval_compare_final
```

## Notes
- This project is a controlled distillation feasibility study, not full pretraining from scratch.
- Adapter files (`adapter_model.safetensors`) contain learned LoRA deltas; evaluation runs base model + adapter.

Final Summary
"This paper successfully challenges the assumption that model extraction requires massive resources. By quantifying a meaningful quality gain (+17% F1) for under $1 USD of electricity, the author provides a necessary reality check for defenders who rely solely on high-volume rate limiting. The 'Patience Attack' proves that a slow, low-volume, low-cost adversary is a viable and dangerous threat."