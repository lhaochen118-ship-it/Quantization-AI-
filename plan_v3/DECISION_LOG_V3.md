# Plan V3 — decision log (append-only)

| ID | Date (UTC) | Decision | Evidence |
|---|---|---|---|
| D-V3-01 | 2026-12-13 | Plan V3 = zero-storage position-seeded subtractive dither of the V cache in hybrid linear-attention LLMs (R1 lead). Gates G0 (prior art, full text), G1 (real cache with FP residual window), G3 (≥2/4 non-Qwen hybrids + Spearman ≥ 0.7 over ≥10 models), G4 (long context); G2 diagnostic. GPU cap 30 GPU-h. No run started yet. | `PLAN_V3.md`, `../plan_v2/b1/r1/R1_REPORT.md` |
| D-V3-02 | 2026-12-13 | Confound recorded before any V3 run: all Qwen3.5 have head_dim 256 + attn_output_gate, the dense controls head_dim 128 without gate. Added H3b (group-size ablation; hybrids with head_dim 128: Nemotron-H/Nano-v2, Falcon-H1, Ring-mini-linear). | `candidate_models.json` |
