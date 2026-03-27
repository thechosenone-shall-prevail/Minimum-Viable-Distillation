# DIS Paper - Final Results Draft (Ready to Paste)

## V. Results

### A. Distillation Across Query Budgets
We evaluated baseline TinyLlama (no distillation) and five distilled students trained on 100, 500, 1000, 2500, and 5000 teacher query pairs. Evaluation used 100 held-out prompts from `data/sft/budget_5000/val.jsonl` with deterministic decoding settings.

**Table I. Performance Across Query Budgets**

| Query Budget | Samples | Avg ROUGE-L F1 | Avg Token F1 | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| Baseline (0) | 100 | 0.1610 | 0.2827 | 7.66 |
| 100 | 100 | 0.1569 | 0.2828 | 13.78 |
| 500 | 100 | 0.1698 | 0.3061 | 13.19 |
| 1000 | 100 | 0.1760 | 0.3035 | 12.73 |
| 2500 | 100 | 0.1923 | 0.3276 | 12.78 |
| 5000 | 100 | 0.1924 | 0.3319 | 13.11 |

### B. Key Quantitative Findings
- 5000-query distillation produced the best overall quality:
  - ROUGE-L F1 improved from 0.1610 to 0.1924 (**+19.48%** vs baseline).
  - Token F1 improved from 0.2827 to 0.3319 (**+17.41%** vs baseline).
- 2500 and 5000 show near-saturation on ROUGE-L, indicating diminishing returns at higher budgets.
- 100-query distillation did not improve ROUGE-L and only marginally changed Token F1, suggesting insufficient budget for consistent transfer.

### C. Efficiency Tradeoff
All distilled variants were slower than baseline:
- Baseline latency: 7.66s
- Distilled latency range: 12.73s to 13.78s

This corresponds to roughly 66% to 80% higher latency, indicating a quality-latency tradeoff under this setup.

### D. End-to-End Runtime on Consumer Hardware
On the experiment machine (Ryzen 9 8940HX, RTX 5060 Laptop 8 GB VRAM, 63 GB RAM), approximate wall-clock runtime was:
- Teacher output collection to 5000 samples (`pentest-expert:latest`): ~40 hours
- Student fine-tuning across budget runs: ~3 hours
- Final multi-variant evaluation: ~3 hours

These measurements indicate that a full extraction-style distillation workflow is time-feasible on consumer hardware, though query collection dominates total runtime.

## VI. Discussion
The final results support the main hypothesis: **behavioral capability transfer increases with query budget on consumer hardware**. Meaningful gains appear by 500 queries, strengthen at 1000, and peak around 2500-5000 in this configuration. The improvement curve is not linear: quality gains taper at higher budgets, while latency remains consistently higher than baseline.

These findings suggest practical extraction-style distillation feasibility without access to teacher weights, while also highlighting that imitation quality and deployment efficiency can diverge.

## VII. Limitations
- Metrics are overlap-based (ROUGE-L F1, token F1) and do not directly measure factual correctness on a labeled benchmark.
- Evaluation used a single held-out set and one seed configuration.
- Additional out-of-distribution evaluation and repeated-seed reporting would further strengthen generalization claims.

## Reproducibility
- Final metric source: `outputs/eval_compare_final/summary.csv`
- Evaluation script: `scripts/04_eval_budgets.py`
- Distilled adapters:
  - `outputs/student_lora_budget100`
  - `outputs/student_lora_budget500`
  - `outputs/student_lora_budget1000`
  - `outputs/student_lora_budget2500`
  - `outputs/student_lora_budget5000`
