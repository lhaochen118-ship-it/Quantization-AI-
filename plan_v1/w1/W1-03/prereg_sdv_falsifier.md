# Preregistration — SDV-KV falsifier (frozen 2026-12-12, before any real-model run)

Status: SDV-KV is **removed from the GPU schedule** (W0-02 overlap ~70–75% > 70% gate, plan §9). This is the single
small diagnostic plan §9 allows; it can only **re-open** the direction, never claim a result.

- Script: `plan_v1/ops/kernels/w2_sdv_falsifier.py` (sha256 in `DECISION_LOG.md` D-V1-04). CPU Kaggle, fp32, no GPU.
- Models: Qwen3-1.7B (rev 70d244cc), Llama-3.2-3B (unsloth mirror, SA-03), Qwen3.5-4B (rev 851bf6e8; 8 full-attention layers only).
- Data: LongBench **dev** split only (W1-01), tasks narrativeqa, gov_report, musique, passage_retrieval_en, lcc, qmsum; first doc with ≥4096 tokens per task, truncated to 4096. Docs 1–2 fit β, docs 3–4 evaluate. Test split untouched.
- Queries: last 192 positions + 192 seeded random positions in the second half (seed 0). K, Q in FP32 (no K quantization).
- V quantizer: per-token asymmetric, group 128 channels, fp16 min/scale (identical bytes for all methods: b + 0.25 bits/value). Methods: RTN (β=0), SD (β=1), SDV-β (per layer × KV head, β* fitted on fit docs, clipped to [0,1]). Bits 2/3/4.
- Metric: per (layer, query head, query) V-read-out error ‖Σ_t a_t (v̂_t − v_t)‖₂.
- **Revival rule (2-bit):** measured err_SD ≤ 0.8·err_RTN on **> 50% of the RTN squared-error mass**, on **every** model. Otherwise SDV-KV stays killed. Secondary outputs (no decision power): aggregate ratios, SDV-β ratios, share of rows with ρ₁ ≥ 0.68, saturation count (must be 0).
- Even if the rule passes, re-opening also needs a single-model PPL check vs per-token V at equal total KV bytes against KIVI-style K4V2 (W0-02 §1). That would be a new scope amendment.
