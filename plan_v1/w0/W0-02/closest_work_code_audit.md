# W0-02 — Closest-work code audit

Audit date: 2026-12-12. All repos were shallow-cloned read-only (`git clone --depth 1`) and inspected by grep/reading. No code was executed.
`gh api` was refused for third-party repos in this session (HTTP 403); public `git clone` worked.
"Pinned" means the HEAD commit at clone time.

Legend for each work: **byte accounting** (what the budget counts), **real kernels** (whether the counted format runs in a low-bit kernel), **formats**, **allocator**, **what is missing relative to the candidate**.

---

## A. SDV-KV (sigma-delta V-cache) — closest works

### A1. arXiv 2611.38968 "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs" — `skytinstone/hybridquant` @ `5032cac2a4c73fccd079edfd4f6653ac25356b47` (2026-12-05)
- **What the code does.** `src/hybridquant/hooks.py` installs store-time quantization hooks on the KV cache and the GDN recurrent state. Error feedback lives in `quant.py` (`QuantSpec.error_feedback`) and `hooks.py` (`stats.ef_residuals`, one fp32 residual per layer). It stores `Q(S + r)` and sets `r = (S + r) − Q(S + r)`. The residual is reset at the prefill store.
- **Scope.** The docstring says "Error feedback (state only)". `config.py` crosses `state_error_feedback` only with state cells and skips EF when `state_bits >= 16`. **The KV path is plain RTN.** The paper (Sec. 4.2) justifies this: "KV errors are independent across tokens".
- **Byte accounting.** The paper reports the EF buffer as an extra 16|S| bits per active request (Sec. 4.3). It is not counted in the paged cache.
- **Kernels.** None. Limitation (i): "Quantization is simulated".
- **Relevance.** This is the nearest *sequence-axis* EF on a decode-time memory. It does not do EF along tokens of the V cache and gives no attention-weighted bound. Its stated reason for not doing EF on KV (per-token errors do not accumulate) is the same reason SDV-KV has little to fix.

### A2. KIVI — `jy-yuan/KIVI` @ `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6` (2025-11-20)
- **What the code does.** K is quantized per channel and V per token, with `k_bits`/`v_bits`, `group_size` and an FP `residual_length` window (`pred_long_bench.py`, `quant/`). A grep for "error feedback"/"carry" finds nothing.
- **Byte accounting.** Codes plus per-group scale and zero. The FP residual window is extra.
- **Kernels.** Yes (Triton/CUDA in `quant/`). V is quantized per token so that "the quantization of one token does not adversely impact the others" (paper Sec. 3). This is the **opposite design choice** to SDV-KV.
- **Relevance.** This is the mandatory equal-byte baseline. SDV-KV keeps K in BF16, so at equal total KV bytes it has to beat KIVI K4V2 / K8V2-type splits, not only V-only per-token.

### A3. KVQuant — `SqueezeAILab/KVQuant` @ `57a238357f0ffe50084670fcd5781c9848f80ea2` (2024-07-09)
- Cloned but not audited line by line. Per the paper: pre-RoPE per-channel K, nuqX non-uniform datatypes, a per-vector dense-and-sparse outlier sidecar (extra bytes), and CUDA kernels. There is no error feedback.

### A4. Not code: TDCommons #10659 (sigma-delta for FP8 attention-score tiles), arXiv 2607.23390 (depth-axis increment EF, telescoping carry), arXiv 2610.18139 (EF coefficient design for weights)
- No official code was found for these. The TDCommons item is a defensive publication. Its sigma-delta accumulator runs across the tile loop of attention-score quantization (FP8), not across stored V tokens.

### A5. Internal: `qlab/probes/sd_probe.py`, `sd_mech.py`, `sd_mech2.py` (branch `claude/adoring-knuth-kq9at3`)
- These are referenced by `experiments/qlab_docs/KV_SD_MECHANISM.md` and were not re-run here. They already implement exact causal emulation of plain (`sd`) and clipped (`sdc`) sigma-delta on K and V with FP residual B=128.

---

## B. FRHTQ (finite-rate, hardware-exact allocation) — closest works

### B1. Intel AutoRound "AutoScheme" (= SignRoundV2 mixed precision, arXiv 2512.04746) — `intel/auto-round` @ `5e39588533f1a4539d24aab422fb958d92ce53bf` (2026-12-11)
- **Allocator.** `auto_round/auto_scheme/delta_loss.py::choose_bits_per_layer_with_path` is a **dynamic program over a bit budget** (states = total bits, keeping the minimum accumulated DeltaLoss). DeltaLoss is **measured** per layer per candidate scheme (gradient × quantization-induced deviation).
- **Legal tiers.** The options are user-supplied *schemes* such as `W2A16`, `W4A16`, MXFP4/6/8, NVFP4 and GGUF `q2_k_s`/`q4_k_s` (docs `auto_scheme_acc.md`). All of them are exportable formats that run in vLLM/llama.cpp.
- **Byte accounting.** `auto_scheme/utils.py::compute_layer_bits` counts code bits plus `n_group·(scale_bits + zp_bits)`. It uses `scale_bits = 8` for `mx_fp`/`nv_fp`/`fp4` and 16 otherwise, zero-points when asymmetric INT, group-count padding via ceil, and GGUF super-group double-quant (`n_super_group·32·2`). There is an `ignore_scale_zp_bits` switch, and the published doc runs use it.
  **Not counted** (no code found): the NVFP4 per-tensor FP32 global scale, tensor/row padding to kernel tile multiples, file-format headers, permutation/g_idx sidecars, and the serialized size of the actual artifact.
- **Gap vs FRHTQ.** There is no exhaustive-oracle regret. The cost is analytic, not measured on serialized bytes. The DP is pruned (`max_states`). Apart from these gaps, this library **already implements FRHTQ's core loop (measured per-layer distortion → DP over legal hardware tiers incl. MXFP4/NVFP4/INT → deployable export)**.

### B2. ExLlamaV2 / EXL2 — `turboderp-org/exllamav2` @ `7dc12af3a81f34ac3f27cd7602ed539b638933ca` (2026-03-04)
- **Measured distortion.** `conversion/measure.py::test_error` computes, for each candidate `QParams` (mixed bit proportions and group sizes inside a matrix), the accuracy `1 − mean‖x_test − x_ref‖_F/‖x_ref‖_F` on calibration hidden states.
- **Exact bits including metadata.** `conversion/qparams.py::total_bits` = q_weight + `groups·16` (scale_max) + `groups·32` (q_groups) + `groups·cols·scale_bits` (q_scale) + `rows·32` (q_invperm) + bias. This is closer to the serialized tensors than any paper we read.
- **Allocator.** `conversion/optimize.py` runs simulated annealing (`ext_c.sim_anneal`) to a `weight_budget = numel·target_bpw`, followed by a greedy fill of leftover budget. It has no optimality certificate.
- **Kernels.** Yes, the EXL2 CUDA kernels serve exactly these mixed layouts.
- **Gap vs FRHTQ.** EXL2 has no paper or theory, uses a heuristic solver, supports no FP4/MX/NV tiers, and has no oracle-regret evaluation. On the claim "measured curves + exact metadata bytes + real kernels" it is **prior art**.

### B3. Q-Palette (arXiv 2509.20214) — `snu-mllab/Q-Palette` @ `025f27f311774d4618fcc0d47e4c8d33ee568a6c` (2026-01-22)
- **Allocator.** `solve_mem_const.py` sets up an MCKP as a MIP (OR-Tools SCIP, 60 s limit). The objective is `Σ a_l·err(Q_q; W_l)` (HIGGS linearity coefficients, measured error). There is a memory constraint (`solve_lat_const.py` adds a latency constraint and layer fusion).
- **Byte accounting.** `lib/utils/mem_op.py::get_layer_mem` = codes (`in·out·bits/8`) + codebook LUT in FP16. `get_constant_mem` adds boolean sign vectors SU/SV. **Per-output-channel scales (`Wscale`) were not found in `get_layer_mem`**, so they appear to be uncounted. The cost is analytic, not serialized.
- **Kernels.** Yes, CUDA kernels for every palette member (`kernels/`). The formats are TCQ/VQ/NUQ, **not** INT/MXFP4/NVFP4 tensor-core formats.

### B4. SFMP (arXiv 2602.01027) — `Nkniexin/SFMP` @ `79957ee3e4bfc6230de55aa9e35e3d76b4cf18ec` (2026-06-09)
- **Allocator.** `sfmp/bitallocation.py` applies quantile thresholds on Fisher-salience blocks. In the 3-level case it grid-searches the proportions `alpha1` in steps of 0.01 under a closed-form distortion `loss_scale(b) = (2**b − 1)**2`. The distortion is **not measured**.
- **Byte accounting.** `calculate_average_bit` = code bits per parameter only. The paper reports block-index and reorder metadata separately (0.006 BPW) and "omit[s]" GPTQ/AWQ parameter overhead as negligible.
- **Kernels.** Yes, a unified block-mixed GEMM (`Inference/GPU`, `Inference/CPU`). INT only.

### B5. BALANCER (IJCAI-26) — `sinuofan/IJCAI2026-BALANCER` @ `57775fd31aac289eb3ec7d1c6efc0cb0b12ed8c9` (2026-05-11)
- **Allocator.** `BALANCER.py::allocate_ranks` greedily adds low-rank ranks under `target_bits = budget_bits·total_params`. Each rank costs `(m+n)·lr_bits (+scale_bits)`. The base cost is `total_params·q_bits`, and per-module minimum bits are hard-coded (`DEFAULT_MIN_Q_BITS`).
- **Byte accounting.** The paper says "unified storage accounting that includes quantized integers and metadata" (one FP16 scale per row). It also says it "export[s] a single set of reconstructed weights". No low-bit serving path was found in the code: quantization is simulated (`quantize_symmetric`, `quantize_2bit_lsq`).
- **Kernels.** None.

### B6. Q-Strata (arXiv 2608.30564) — `snu-mllab/Q-Strata` @ `ffe87aa10b491696c6660bf80bd4157766a4b690` (2026-08-30)
- The repo contains only `README.md`: "Code coming soon!". **Code is not available.** From the paper: the bit cost includes "scale and zero-point overhead", the inner MCKP is solved exactly with Gurobi, and the outer stage is a lazy greedy on model-level JSD. Scope is MoE.

### B7. AMQ (arXiv 2509.12019) — `dlwns147/amq` @ `618334902a5b43813607caf73025fc9595a55026` (2026-04-29)
- Cloned; it vendors HQQ kernels (`amq/kernel/hqq`, with torchao/vLLM backends). The search code (`amq/search/space.py`) was not audited further.

### B8. Not inspected (no official code found or not cloned)
- **ScaleBITS (2602.17698):** no repo link in the paper. The paper describes a Triton proof-of-concept kernel, and its budget is `(1/N)Σ b_i` code bits.
- **HIGGS (2411.17525):** not cloned.
- **WaterSIC (2603.04956):** code at `github.com/egorlifar/watersic`, not cloned. It is entropy-coded, so there is no hardware format by construction.
- **HRQMM-II (2605.13768), RateQuant (2605.06675), GAMMA (2605.18475), MixQuant (2607.23047):** not cloned.

### B9. Internal tier line (`experiments/qlab_docs/HANDOFF.md`, branch `claude/adoring-knuth-kq9at3`)
- It already implements Fisher-weighted **measured** per-row D-R curves and a global Lagrangian with a dual gap ≤ 1.9e-6. Its byte ledger charges 16 b/row for the permutation and 4 b/row for the tier id, charges `g_idx` to the act-order baseline, and asserts `bpw ≤ budget` in every job. A real mixed-bit kernel reaches parity at M=1 (1.005–1.043× uniform).
- Its key negative result applies directly to FRHTQ's FP4 tiers: **"No gain at 4 bit"** (E(b) falls about 4× per bit, so at ~4 bit there is nothing left to redistribute while metadata overhead is still paid).

---

## C. SEA/FORQ, CNRG
- **OnPTQ (2609.36828), Quantization Inflates Reasoning (2606.25519):** no official code links found in the paper text (2606.25519 links auto-round only as a tool). Not audited.
- **MixQuant (2607.23047):** not cloned.

## Bottom line for the code audit
1. For FRHTQ, the combination "measured per-unit distortion + legal deployable tiers (INT/MXFP4/NVFP4/GGUF) + DP under a metadata-aware bit budget" **exists in maintained open-source code**: AutoRound AutoScheme, and EXL2 for INT-like tiers with the most complete metadata ledger. What none of the audited codes do is (i) budget on **serialized artifact bytes** (global FP32 scales, tile padding, sidecars, headers) and (ii) report regret against an exhaustive legal-plan oracle.
2. For SDV-KV, no audited code applies error feedback along the token axis of the V cache. The only sequence-axis EF code (hybridquant) applies it to the recurrent state and explicitly leaves the KV cache on RTN.
