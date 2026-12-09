# PLAN V14 — kernel parity, Llama-3-70B, theory, 2-D allocation (tier × SliM)  (DRAFT, 09/12)

This is a plan, not a locked protocol. `PROTOCOL_V14.md` is written and locked after Phase 0 (feasibility probes)
and after every new code path passes its equivalence gate, and **before any V14 measurement job runs**.

Goal: move the paper from "useful heuristic with caveats" to an A*-level submission by closing the four gaps of
the V13 review, in priority order:
1. tier is 6–23 % slower than uniform in the V13 kernel;
2. there is no 70B model;
3. there is no theory;
4. tier loses to SliM-LLM at W2 on small models.

## GPU-saving rules (no loss of accuracy or of evidence) — revised after auditing the V13 logs

Audit of the 42 V13 kernel logs (`kaggle_log.txt`, time from boot to `model=` versus `DONE`) shows that most GPU
time was spent on things other than computation.

**S1. Model loading cost 38.5 % of all V13 GPU hours (8.9 of 23.2 GPU h).** The GPU sat idle meanwhile.

| model | load time | share of job |
|---|---|---|
| Llama-2-13B (3 mounted parts) | 4 715 s, ≈ 5.5 MB/s | 62 % |
| Llama-3-8B | 187 s | 12 % |
| Qwen2.5-3B | 100 s | 15 % |

At the 13B rate, 141 GB of 70B weights would take ~7 h *per job*.

The cause is `from_pretrained` doing random, lazy (mmap) access to safetensors on the mounted `/kaggle/input`
filesystem. Fix:
1. Read every shard **sequentially, with large blocks and several threads**, into host RAM, or into local disk if RAM is short.
2. Then load from there.
3. For 70B, re-shard the weights **on the free CPU asset kernels** into one file per decoder layer, so streaming reads each layer exactly once, sequentially. While the GPU computes layer ℓ, a background thread prefetches layer ℓ+1 (double buffering).

The Phase-0 probe measures the sequential throughput and the time saved on 13B before anything else is built. This is lesson A40.

**S2. Merge per-model work into few jobs, and share the FP pass.** A 70B job set of 3 instead of 5, with no method dropped:
- One full-precision pass already produces everything that does not depend on a quantized model:
  - bf16 PPL and bf16 zero-shot;
  - H (input Gram) and the D-R curves for the GPTQ base;
  - the output Fisher.
- Each quantized variant still gets its own true-sequential pass. That is the method, and it is not shortcut.

**S3. Reuse V13 results instead of rerunning them, but only with a bit-exact reproduction check.**
- V13 already holds, for Qwen2.5-3B seeds 0–2 and Llama-3-8B seed 0, the per-window NLL of:
  - slim, gptq, and tier (GPTQ) at W2g64 and W3g128;
  - Deviation-1 tier at SliM's bytes.
- These come from the same calibration seed (sha recorded), the same eval windows, the same RTX hardware, and deterministic code (GPTQ reproduces exactly; Fisher shown deterministic in H-DET).
- The V14 2-D jobs on those cells compute only `tier_slim`, plus one **anchor**: gptq, recomputed.
- The analysis requires all of these to be identical before it reuses the V13 numbers:
  - the anchor's per-window NLL vs V13;
  - the calibration sha256;
  - the bf16 per-window NLL.
- If any differs, that cell falls back to a full in-job comparison (the job config already carries the full method list behind a flag).

Only Llama-3-8B seeds 1–2 need full jobs.

**S4. 70B baseline pruning backed by data.**
- GPTQ without act-order is dropped at 70B W3g128.
- In all 9 Llama-family W3g128 runs of V11–V13, act-order was better (noact/act PPL ratio):
  - Llama-3-8B: 1.285;
  - Llama-2-13B: 1.005;
  - Llama-3.2-3B: 63–139.
- Noact was ahead only on Phi-3.5 (0.97). This saves one 70B sequential pass (~36 min).
- Stated in the protocol, with this table.

**S5. Zero-shot is the 70B cost driver: HellaSwag is 69 % of zero-shot time (105 of 152 s on 3B).**
- Shared-context scoring of HellaSwag encodes the context once for the 4 endings. It is mathematically identical to per-choice scoring, and is checked against the V12 8B/3B numbers before use.
- This roughly halves zero-shot time.
- Zero-shot runs only for fp16, GPTQ, and tier.

**S6. Move every non-GPU step to free CPU kernels or to this container.**
- On CPU kernels: re-sharding, tokenisation of eval/zero-shot sets, and sha checks.
- In this container:
  - theory T2–T4, from the 156 stored `dr_curves.pt` (7.8 GB);
  - kernel correctness, in the Triton interpreter.
- The T1 proxy-fidelity check runs **inside** the Llama-3-8B seed-1 job, which has the model, Fisher and curves loaded already: ~10 extra minutes instead of a separate job.

**S7. Fail fast instead of failing after 8 h.**
1. A **2-layer truncated Llama-3-70B dry run**: `num_hidden_layers=2`, real 70B widths, every code path (streaming Fisher, AWQ, rot, tier, zero-shot), ~10 min on RTX.
2. CPU tests on tiny random Llamas with 70B-like GQA ratios.
3. A peak-memory estimator checked against the dry run.
4. Each job saves results per variant as soon as it has them (already done), and each 70B job is estimated at ≤ 6 h.

**S8. Hardware choice.** Kaggle quota is counted in hours whatever the GPU, so everything heavy runs on RTX PRO 6000, the fastest. L4 is used only for the L4 speed timing. No T4.

**S9. One shared public dataset, mounted by every kernel: `qlab-shared-v14`.** Created 09/12 on acc21, public, 27 MB, next to `qlab-assets`, which is unchanged. It contains:
1. **Zero-shot task files** at the V12/V13 pinned revisions, sha256 equal to the V12 provenance. Licences are listed in the dataset description: ARC (CC BY-SA), HellaSwag (MIT), PIQA (AFL-3.0), WinoGrande (CC-BY), LAMBADA (CC BY), WikiText-2 train (CC BY-SA). New accounts no longer need a private per-account zero-shot kernel. The files use the qlab asset layout and manifest, so the existing `local_asset` lookup finds them with no code change.
2. **`pretok/`:** token ids of the WikiText-2 test windows, the C4 validation windows, and the C4 calibration samples (seeds 0–2), for the Qwen2.5 and Llama-3 tokenizers.
   - The sha256 equals the V13 provenance for all 8 tensors that V13 recorded; Llama-3 seeds 1–2 have no V13 run.
   - The Llama-3-70B mirror's `tokenizer.json` is byte-identical to Llama-3-8B's, so the 70B jobs use the same files.
   - Jobs load these instead of parsing the 300 MB C4-train file: −20 to 30 s of GPU time per job, measured here. The tensor sha is still checked and logged.
3. **Later: the 70B output Fisher from L70-G** (derived statistics, not weights). It is added as a new dataset version for L70-A and L70-R; see S12.

**Model weights stay private** in per-account kernels (licences: Llama 2/3, Qwen research licence). The 70B weights are staged on **2 accounts only**: 3 jobs ≈ 11 GPU h fit in one account's 30 h weekly quota, and the second account is for parallelism and backup.

**S10. Fast SliM group search (the largest remaining lever).**
- In V13, SliM costs 5.6–10× GPTQ, measured on 8B: 1 186 s (W3g128) and 2 093 s (W2g64) against 211 s. About 80–88 % of that is the KL search over the number k of b±1 groups: for each candidate, a full x·W_kᵀ over 128 × 2048 tokens.
- `tier_slim` needs about 6 such searches per matrix: 3 tiers in pass 1 and 3 in the final pass. Run naively, the 2-D block would cost ≈ 25 GPU h.
- Candidates k and k+1 differ in exactly 2 column groups. So y_{k+1} = y_k + x_{G_lo}·ΔW_loᵀ + x_{G_hi}·ΔW_hiᵀ, which costs 2g/K of a full product.
- The KL formula is unchanged (the reference's clamp(1e-6) included), samples are batched, and an estimated 3–10× is saved on the search.
- Same algorithm, different rounding order: the reference runs these products in TF32.
- **Gate:** on Qwen2.5-3B seed 0, both cells, all matrices, the fast search must choose the same k as the reference search on every matrix. If it does not, the fast search is not used. Its cost is one reference SliM run, ≈ 25 min.
- The **SliM baseline** in the new Llama-3-8B seed 1–2 jobs always uses the reference search (baseline fidelity first). Only `tier_slim` uses the fast search, and it passes the gate "all rows at tier b ≡ slim with fast search".

**S11. Several jobs per RTX session (concurrency), measured before use.**
- Kaggle counts quota per session hour, not per unit of GPU utilisation. Small-model jobs are partly CPU- and launch-bound (Python column loops in GPTQ and SQC) and use 24–32 GB (Qwen2.5-3B) or 43–51 GB (Llama-3-8B) of the 96 GB.
- The Phase-0 probe runs the same Qwen pass-1 segment 1×, 2× and 3× concurrently and measures throughput. Results must be **bit-identical** to the solo run.
- Adopted only if 2 concurrent jobs finish in ≤ 1.4× the solo time (≥ 30 % saving).
- Expected use: 3 Qwen seeds in one session; 2 Llama-3-8B jobs per session.

**S12. 70B ordering: L70-G first (fail-fast), then L70-A and L70-R import its Fisher.**
- L70-G is the main result and the first full-size test of the streaming engine. If it fails, no other 70B hours have been spent.
- The output Fisher is method-independent:
  - rotation acts on inputs, so f is identical;
  - AWQ scales v/up rows by 1/s, so f_r becomes s_r² f_r, exactly;
  - the deterministic Fisher makes it bit-reproducible.
- L70-A and L70-R therefore load it from `qlab-shared-v14` (−2 × 15 min) and recompute only a 16-sample probe, which must equal the imported values on those samples.

**S13. Merge cells and skip proven re-checks in small-model jobs.**
- One job per (model, seed) runs both cells W2g64 and W3g128. It shares the load, the data, the Fisher (cell-independent), and the anchor.
- The bf16 eval and the 2× Fisher determinism probe are skipped in 3B/8B jobs: the probe was identical in 34/34 V13 jobs, and the bf16 per-window NLL is already stored. Both are kept in the 70B jobs (new engine).
- GPTQ noact is dropped for the Llama-3-8B seed 1–2 jobs too: act-order was better in every 8B cell (noact/act 1.015–2.05).

**S14. No hardware switching for reused cells.** Reused V13 baselines are RTX numbers, so every job that is compared with them runs on RTX only (`rtx_only`), and the anchors check this. L4×4 is used only for the L4 speed timing.

**Estimate (V13 phase timings scaled by parameter count; zero-shot scaled from the 3B log; buffer ≈ 20 %).** The 2-D row of the previous revision missed the ~6 SliM searches per matrix; it is corrected here.

| block | first draft | rev. 1 | rev. 2 (S9–S14) |
|---|---|---|---|
| 70B (3 jobs) | ≈ 30 | ≈ 11 | ≈ 10 |
| 2-D + 8B seeds | ≈ 18 | ≈ 11 (understated; really ≈ 25) | ≈ 10, or ≈ 7 with S11 |
| kernel timing (L4 + RTX) | ≈ 2 | ≈ 1.5 | ≈ 1.5 |
| T1 check | ≈ 1 | ≈ 0.2 | ≈ 0.2 |
| probe + dry run + S10/S11 gates | ≈ 0.3 | ≈ 0.7 | ≈ 1.2 |
| **total** | **≈ 50–65** | **≈ 25–30 (really ≈ 40)** | **≈ 20–23 GPU h** |

Same hypotheses, same models, same cells, same statistics. The only baseline changes are S4 and S13: GPTQ noact is dropped where data show act-order always wins.

---

## Phase 0 results (09/12)

| check | result |
|---|---|
| RTX PRO 6000 machine | 177 GB RAM (cgroup 188 GB), 48 CPUs, `/dev/shm` 87 GB, local disk (`/`) 2.5 TB free, `/kaggle/working` 20 GB. bf16 GEMM 410 TFLOP/s, TF32 212, pinned H2D 53 GB/s. `/kaggle/input` is `fuse.gcsfuse` |
| **Anchor (S3)** | V13 release code, new session and machine: Qwen2.5-3B s0 bf16 and GPTQ W3g128 per-window NLL (wt2 + c4) **bit-identical to V13**, calib sha equal. Reusing V13 baselines is valid |
| **Concurrency (S11)** | same job ×1 / ×2 / ×3 in one session: wall 277 s / 318 s / 446 s, i.e. **2 jobs in 1.15× (−42 % GPU h), 3 jobs in 1.61× (−46 %)**. All 6 runs bit-identical to V13. GPTQ phase 131 → 207 → 289 s (CPU/launch-bound, overlaps well); eval 23 → 47 → 70 s (GPU-bound, no gain) |
| 70B staging | 10 CPU kernels on 1 account (≤ 4 at a time), 15.4 GB each in ~4 min, ~20 min total, 0 GPU h. Re-sharding verified bit-exact against the original shards on Qwen2.5-3B (98/98 tensors) |
| 70B mount | one kernel mounts all 10 parts: 141.2 GB, 141 files, 80/80 layers + top, **sha256 all equal**. CPU-machine sequential read 0.15 GB/s (1 thread), 0.31 GB/s (8 threads, with hashing) |
| RTX weight-loading test | lost to a probe bug (A41); measured instead in the 70B truncated dry run, which needs RTX anyway |
| Theory T2–T4 (CPU, stored jobs) | see `analysis/THEORY_V14_EXPLORATORY.md`: T2 holds (max relative duality gap 1.9e-6 over 146 jobs). T3: the continuous closed form does **not** predict gains (ρ = 0.07); the discrete proxy ratio does (ρ = 0.60, p = 5e-5), so it becomes the pre-registered predictor, tested out of sample. T4: rotation keeps the dispersion of log f across rows, and increases that of log c |

**Decision:**
- 70B is feasible: RAM ≥ 160 GB, mount OK.
- Weights are copied once from gcsfuse to local disk (or read per layer into RAM), then streamed. The plan does not count on the full model fitting in RAM next to the caches (141 + ~20 GB, too tight).
- Concurrency is adopted for 3B/8B jobs (2–3 per session).
- Quota until the 12/12 reset: 13 RTX accounts with 1.9–8.3 h each (≈ 62 h).

---

## WP1 — Kernel that is not slower than uniform (priority 1)

**Diagnosis of V13.**
- `fused`: one launch, but the planes for 3-bit and 4-bit are constexpr-enabled for the whole grid. Every program therefore issues masked loads and unpack code for all three planes.
- `seg`: one launch per bit width, so there are small grids, tail effects and 3 launches.

The data volume equals uniform, so the 6–23 % is overhead, not bandwidth.

**Design v2 (`tier_dispatch`).**
- Rows are stored sorted by bit width (as now). A per-program **block table** (`row_start`, `n_rows`, `bits`) is built offline. Every BLOCK_N tile of output rows is uniform in bit width; at most 2 boundary tiles per matrix are split.
- One launch. Each program reads its table entry and takes a **runtime scalar branch** to the specialised 2-, 3- or 4-bit body, which is the *same* code path as the uniform kernel. So a tile costs exactly what a uniform tile of that width costs.
- The epilogue writes `y[:, perm[j]]` (in-kernel scatter, already measured at +2 % in V13 `fused_perm`). This removes any need to fold permutations into the next layer, which is impossible for o/down (residual stream), q/k (RoPE pairs), and gate/up (elementwise product).
- Same split-K and autotune space as uniform. The tile config is chosen per (shape, M) by the same autotuner for both methods, so the comparison is fair.
- Optional `tile_align` allocation: round each tier's row count to a multiple of BLOCK_N by moving the marginal rows in Lagrangian order. The proxy-loss cost is reported on CPU from the stored curves; it is expected to be < 0.1 %.

**Measurements.**
- Layer = the 7 Llama-3-8B linears; plus Llama-2-13B and Llama-3-70B shapes.
- M ∈ {1, 8, 32}, CUDA graph, cold L2, median of 200, on L4 and RTX PRO 6000.
- Report GB/s against the peak.
- New: **end-to-end decode step**. All 32 Llama-3-8B layers run in one CUDA graph: linears through the kernel, plus RMSNorm, RoPE, SDPA with a 1024-token KV cache, and the LM head in fp16. Reported as tokens/s for fp16, uniform, and tier at the same bytes.

**Pre-registered criterion (H-SPEED).**
- tier_dispatch / uniform layer time ≤ 1.05 at M = 1, in all 4 combinations of {L4, RTX} × {W3g128, W2g64}.
- Secondary:
  - the same ratio at M = 8 and 32;
  - E2E tokens/s ratio ≥ 0.95.

**Fallback if not met.**
- The paper states the measured overhead and frames tier as "free with a mixed-precision kernel".
- The storage format (≤ 3 uniform sub-matrices per linear) runs on any uniform kernel with ≤ 3 launches; the E2E number under CUDA graphs is reported.

Code: `speed.py` v2 (background agent, as in V13), `test_speed.py` extended (interpreter, bit-exact against the fp32 reference).

## WP2 — Llama-3-70B at 3 bits, with zero-shot (priority 2)

**Model.**
- `NousResearch/Meta-Llama-3-70B`: an ungated mirror of meta-llama/Meta-Llama-3-70B, 30 safetensors shards, 141.1 GB bf16, revision pinned.
- Licence: kept in PRIVATE per-account kernels only, as for 13B.
- Split into 8 kernels of ≤ 18 GB (Kaggle output limit ~20 GB), built by `assets_kernel.py` with `QLAB_ASSET_FILES`, on as few accounts as the jobs need (planned: 4).

**Why the current code cannot run it.** `load_model` puts the whole model on the GPU; 141 GB > 96 GB.

**New streaming engine (`qlab.py`, used only when the model does not fit).**
- **Weights.** The model is built on the meta device. Each decoder layer is materialised from the mounted safetensors (`safe_open`), kept in host RAM if it fits (pinned when possible), and moved to the GPU only while it runs. Embedding, final norm and LM head stay on the GPU.
- **Pass 1 (H, D-R curves).** Layer by layer, as now. The calibration cache is 128 × 2048 × 8192 × 2 B = 4.3 GB on the GPU.
- **Fisher.** Exact, layered backprop:
  - Forward over a chunk of samples, storing only the 81 layer-boundary states.
  - Backward layer by layer: reload the layer, recompute it with grad, apply `backward(grad_out)`, and collect ∂L/∂y² of every linear through the same hooks.
  - Pass ∂L/∂h_in down.
  - Same deterministic settings. Chunk size is chosen from free memory.
  - The result is identical in exact arithmetic to the resident `output_fisher`.
- **Quantization and PPL.** True-sequential, one pass. After layer ℓ is quantized, the calibration cache **and the WikiText2/C4 eval caches** (4.7 + 8.6 GB) are pushed through the quantized layer. PPL is therefore obtained without ever holding the whole quantized model.
- **Zero-shot.**
  - The quantized layer is kept in host RAM as dequantized bf16. It overwrites the fp weights; a second variant re-reads the fp weights from disk.
  - Zero-shot sequences are run in chunks of ~256k tokens per weight pass.
  - HellaSwag uses **shared-context scoring**: the context is encoded once and the 4 endings are scored with its KV states. This is bit-identical to lm-eval's per-choice scoring up to fp reduction order; checked on 8B (V12 numbers) before use. It cuts zero-shot tokens from ~5.6 M to ~3.4 M.
- **Equivalence gate (before any 70B job).** On Qwen2.5-3B and Llama-3-8B, the streaming engine forced on must reproduce the resident engine:
  - Fisher max relative difference ≤ 1e-6;
  - identical allocation;
  - PPL difference ≤ 1e-4.

**Phase 0 probes (go/no-go, before staging the 70B assets on more than 1 account).**
1. RTX probe kernel (15 min), logged and stored. It also measures the S1 fix on the mounted 13B parts: old `from_pretrained` time versus sequential multi-threaded pre-read and then load. It records:
   - `/proc/meminfo` and the cgroup memory limit;
   - `nproc`;
   - `df` of `/kaggle/working` and `/tmp`;
   - read GB/s from `/kaggle/input` (on the mounted 13B parts);
   - pinned-memory H2D GB/s;
   - bf16 GEMM TFLOP/s.
2. One account builds the 8 parts, then a CPU kernel mounts all 8 and sha256-checks them. This tests the total-input size limit.

**Decision.**
| host RAM | plan |
|---|---|
| ≥ 160 GB | all weights in RAM |
| 80–160 GB | GPU keeps ~40 layers resident, RAM the rest |
| < 80 GB | disk streaming with page cache; Fisher chunk = 8 samples. If the estimated time exceeds 10 h per job, fall back to Qwen2.5-32B (65 GB, 4 parts), stated as a deviation. |

If the 8-part mount fails, the same fallback applies.

**Jobs (seed 0; W3g128; C4 calibration 128 × 2048; WikiText2 + C4 PPL at 2048; `fisher_det`; RTX only).** Phase times are scaled from the 13B logs (×5.4 compute). Zero-shot is ≈ 35 min per configuration with shared-context HellaSwag.

| job | content | est. compute |
|---|---|---|
| L70-G | bf16 PPL + bf16 zero-shot; pass 1 (GPTQ base) + Fisher; gptq (act) and tier, each with PPL + zero-shot | ≈ 3.8 h |
| L70-A | AWQ search (≈ 1.5 h); pass 1 (AWQ-GPTQ and AWQ-RTN curves) + Fisher; awq_rtn, tier_rtnq, gptq (awq), tier (awq) | ≈ 3.6 h |
| L70-R | pass 1 (rot) + Fisher; gptq (rot), tier (rot) | ≈ 1.9 h |

**H-70B (primary).** 4 paired comparisons, Holm:
- tier vs GPTQ (act-order; S4);
- tier_rtnq vs awq_rtn;
- tier(awq) vs gptq(awq);
- tier(rot) vs gptq(rot).

HOLDS if ≥ 3 significant wins and 0 significant losses.

**H-70B-ZS (secondary).**
- Mean accuracy over 6 tasks: tier vs GPTQ.
- Paired bootstrap over items, pooled per task. Reported with CI.
- Claim "non-inferior" only if the lower CI bound is > −0.5 pt.

**VAL-70B.**
- fp16 WikiText2 PPL (2048) within ±0.05 of the published 2.86.
- GPTQ and AWQ W3g128 within the ranges of Huang et al. 2024. The table is copied into the protocol before locking.

## WP3 — Theory: why output-Fisher × row D-R, and how good the allocation is (priority 3)

Four results. Each has a statement for the paper and a pre-registered empirical check.

**T1 — the objective is a second-order bound.**
- Under the K-FAC (Kronecker) approximation of the Fisher of a linear layer, F ≈ G ⊗ H, with G = E[g gᵀ] over outputs and H = E[x xᵀ] over inputs.
- The expected loss increase of a weight perturbation Δ is ½ Σ_{r,s} G_rs Δ_r H Δ_sᵀ.
- If quantization errors of different rows are uncorrelated (independent rounding), the cross terms vanish in expectation. Then ΔL ≈ ½ Σ_r G_rr · Δ_r H Δ_rᵀ = ½ Σ_r f_r E_r(b_r), which is exactly the tier score (output Fisher f_r = G_rr, per-row output error E_r).
- Check: a small GPU job (L4, ≈ 1 h; Qwen2.5-3B and Llama-3.2-3B). For each of 7 module types × 4 layers, apply the real tier/uniform quantization error to one matrix at a time and measure the actual ΔL on 32 held-out C4 sequences, versus ½ Σ f_r E_r.
- Pre-registered:
  - Spearman ρ(pred, actual) ≥ 0.8 across matrices;
  - measured cross-row share |Σ_{r≠s}| / Σ_r ≤ 0.2 (median).

**T2 — the allocator is certifiably optimal for that objective.**
- The allocation is a multiple-choice knapsack.
- For every λ, the Lagrangian dual g(λ) = Σ_i min_k (D_ik + λ C_ik) − λB is a lower bound on the optimum, for *any* row-wise allocation with the same bit set and byte ledger.
- Our solution is within a gap that we certify per instance.
- Proposition: the gap ≤ max_i (one item's step), i.e. O(1/N_rows) relative.
- Check (CPU, all stored instances): the relative duality gap ≤ 1e-4 in every cell. If it holds, any remaining sub-optimality comes from the proxy, not the optimiser.

**T3 — closed-form gain and when it vanishes.**
- With the high-rate model D_r(b) ≈ c_r 2^{-2b} and weights w_r = f_r c_r, continuous reverse water-filling gives b_r = b̄ + ½ log2(w_r / GM(w)). The proxy loss ratio tier/uniform is GM(w)/AM(w).
- Clipping to {2, 3, 4} gives a computable bound.
- Predictions:
  - the gain grows with the dispersion of log w across rows;
  - at W4 the set {2,3,4} can only move down, so the gain shrinks (matches 13B W4).
- Check (CPU plus stored results):
  - Spearman ρ between the predicted log-gain (from E, F of each job) and the measured ΔNLL across all ~60 stored cells (V10–V13): ρ ≥ 0.5, p < 0.01.
  - Also report how much of the variance the proxy ratio stored in `summary.json` explains.

**T4 — orthogonality explained.**
- Rotation and AWQ act on the input side (columns). They change c_r (row error constants) but not the output Fisher f_r, which depends only on the gradient w.r.t. outputs.
- Prediction: under rotation the dispersion of log f across rows is unchanged (± 10 %), while the dispersion of log c changes. The tier gain remains because f dispersion remains.
- SliM's column-group allocation exploits the column dispersion; tier exploits the row dispersion. For a separable w_{r,g} ≈ a_r · b_g the log-gains add, which motivates WP4.
- Check (CPU): from the V13 base/rot/awq `dr_curves.pt` of the same model, seed, and calibration.

Output: `analysis/theory_v14.py` → `RESULTS_V14.md` section THEORY. Proofs go to `paper/theory.md`, formal statements plus assumptions.

## WP4 — 2-D allocation: tier rows × SliM column groups (priority 4)

**Method `tier_slim`.**
- The base quantizer is SliM-LLM at mean bit t: SBA KL search for its column-group pattern at mean t, plus SQC/GPTQ inside.
- The tier D-R curves are SliM's per-row output errors at t ∈ {2, 3, 4}. Each row r is quantized by SliM at mean t_r, with the group pattern of that tier.
- Ledger (exact):
  - 3 group-bit patterns per matrix;
  - per-row tier ids;
  - SliM's (scale, mean) charges at fp16;
  - no act-order index unless SliM stores one.
- At W2 the {2,3,4} set has no room at SliM's own group size (as in V13 Deviation 1). So two tier group sizes are pre-registered, tg ∈ {64, 128}; tg128 frees scale bytes for upgrades.
- Budget = SliM's measured bytes in the same job (tolerance + 0.0005 bpw, reported).

**Equivalence gate.** With all rows forced to tier b, `tier_slim` must reproduce `slim` bit-exactly.

**Jobs.**
- Qwen2.5-3B and Llama-3-8B, each at {W2g64, W3g128}, seeds {0, 1, 2}: 12 jobs.
- Each job runs slim, gptq, tier (GPTQ), and tier_slim.
- Llama-3-8B seeds 1 and 2 also answer the "one seed at 8B" critique.

**H-2D (primary).**
- tier_slim vs slim, 4 cells (pooled over 3 seeds); at W2 the better of tg64 and tg128 counts only if both are included in the Holm family (6 tests).
- HOLDS if ≥ 3 of the 4 cells show a significant win and 0 cells a significant loss.

**H-2D-b (secondary).** tier_slim vs tier (GPTQ), same 4 cells. This tests whether the column dimension adds on top of rows.

**H-SEED8B (secondary, robustness).**
- tier vs best GPTQ at Llama-3-8B W2g64 and W3g128, pooled over 3 seeds.
- Must keep the V11/V12 sign, and be significant.

---

## Order of work and duration
| phase | content | GPU | wall time |
|---|---|---|---|
| 0 | RTX probe; build 8 parts on 1 account; mount probe; WP3 T2–T4 on CPU (runs while waiting) | ≈ 0.3 h | ~0.5 day |
| 1 | Code: streaming engine and its equivalence gate (main session); kernel v2 (1 background agent); tier_slim and its gate; theory scripts. All tests on CPU, then 1 GPU smoke per new path. Lock `PROTOCOL_V14.md`. | ≈ 2 h | ~1 day |
| 2 | 70B parts on the job accounts (CPU kernels); release; run all jobs (orchestrator with `rtx_only`; kernel on L4 and RTX) | ≈ 20–23 h | ~1.5–2 days (70B jobs are the long pole) |
| 3 | `analyze_v14.py` → `RESULTS_V14.md`; lessons; update the paper claims | 0 | ~0.5 day |

Total ≈ 3–4 days of wall time if the probe says RAM ≥ 80 GB.

## Risks and pre-planned answers
| risk | answer |
|---|---|
| 70B does not fit in RAM / input mount limit | fallback order: GPU+RAM split → disk streaming → Qwen2.5-32B (stated deviation) |
| A 70B job exceeds the 12 h session limit | the job splits by method (as in the table); if pass 1 + Fisher alone exceed 6 h, the curves and Fisher are saved as the job's output (< 1 GB) and a chained job mounts them (orchestrator `deps`) |
| Kernel v2 still > 1.05× | fallback framing (WP1) with E2E numbers; no claim of parity |
| T1/T3 correlations fail | reported as a negative result; the paper then presents the objective as a heuristic motivated by T1 and keeps T2 (the certificate holds regardless) |
| tier_slim loses to slim at W2 | reported; the paper's position becomes "orthogonal to quantizers (H-ORTH), complementary at W3" |
| Licence / public repo | 70B weights only in private kernels; account names anonymised by the pre-commit hook; no tokens in the repo |

## What will NOT be done (to save GPU)
- No 70B at W2, W4, more seeds, or SliM.
- No zero-shot for AWQ/rot at 70B.
- No new 3B/8B zero-shot beyond V12.
