# Zero-shot scorer check vs lm-evaluation-harness (09/12, before PROTOCOL_V12 was locked)

`jobs.py: zeroshot_eval` compared with `lm_eval==0.4.13` (`simple_evaluate`, model `hf`,
`HuggingFaceTB/SmolLM2-135M`, fp32, CPU, `limit=150`, same HF dataset files as staged for the kernels).

| task | lm-eval acc | ours acc | lm-eval acc_norm | ours acc_norm | per-doc mismatches |
|---|---|---|---|---|---|
| arc_easy | 0.5867 | 0.5867 | 0.5600 | 0.5600 | 0 / 150 |
| arc_challenge | 0.2533 | 0.2533 | 0.3067 | 0.3067 | 0 / 150 |
| hellaswag | 0.4067 | 0.4067 | 0.4867 | 0.4867 | 0 / 150 |
| piqa | 0.6600 | 0.6600 | 0.6933 | 0.6933 | 0 / 150 |
| winogrande | 0.4933 | 0.4933 | — | — | 0 / 150 |
| lambada_openai | 0.4333 (ppl 21.678) | 0.4333 (ppl 21.678) | — | — | 0 / 150 |
