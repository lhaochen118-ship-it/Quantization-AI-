# V11 audit (09/12) — code/formula errors that could affect the reported metrics

Checked: GPTQ port (act_order, groups, damping), RTN, row/matrix byte ledger, Lagrangian allocator + budget assert,
sequential quantization driver, Fisher (loss scale, ctx), eval PPL (per-window mean NLL, wikitext2/C4 windows),
calibration sampling (seeded), analysis (best-GPTQ choice, bootstrap, DerSimonian–Laird, Holm, sign test),
and provenance of every V11 job (dtype, Fisher ctx, calib seed + sha, eval-window sha, tier_group, act_order).

**No bug that changes any number or verdict. No GPU rerun needed.**

Findings to disclose in the paper:
1. **Seeds share the same eval windows** → per-seed estimates are correlated (window-noise correlation ρ = −0.3…0.9),
   while DL pooling treats them as independent, so the locked pooled p-values are too small in magnitude.
   Correlation-aware re-analysis (window bootstrap of the seed-mean + between-seed variance/k, z, Holm over 18):
   significant wins = Llama 2/6, Qwen2.5 5/6, Phi-3.5 5/6, 0 losses → **C1/C2 verdicts identical**.
   With a Student-t on k = 3 seeds (very conservative) most cells lose significance: a power limit of 3 seeds.
2. **Ledger asymmetry (tiny, favours tier):** the budget charges act_order g_idx (32 bits/input column) to the uniform
   baseline; when best GPTQ is the no-act variant it does not need g_idx. Extra budget for tier ≈ 32/rows bpw
   ≈ 0.004–0.01 bpw (≈0.3% of a W3 budget) → expected effect ≲0.002 nats, far below the reported ΔNLL.
3. Fisher context differs by model (Qwen3-1.7B on T4: 512 after OOM; others 2048) but is constant across seeds
   and methods within a model, so the comparisons are unaffected.
