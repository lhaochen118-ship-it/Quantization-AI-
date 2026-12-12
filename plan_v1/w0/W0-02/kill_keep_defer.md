# W0-02 — KILL / KEEP / ADJUST / DEFER decisions

Date: 2026-12-12. Inputs: `novelty_matrix_v1.csv` (36 rows), `closest_work_code_audit.md`, and the internal evidence listed below.
Gates applied: (G1) SEA/FORQ cannot be called novel on on-policy, branch-consequence or Fisher weighting alone; (G2) generic mixed precision, waterfilling and error feedback are not novelty claims; (G3) if prior art overlaps more than 70% of a direction's contribution, the direction is removed from the GPU schedule and kept only as a baseline or related work.
Overlap percentages are reviewer-style judgement estimates, not measurements.

| Direction | Verdict | Prior-art overlap (est.) | GPU hours now |
|---|---|---|---|
| SDV-KV | **KILL** (remove from GPU schedule; a CPU-only diagnostic may run and is archived as an analysis note) | ~70–75% of the contribution, plus negative internal evidence | 0 |
| FRHTQ | **KILL as a standalone direction**; ADJUST: fold the byte-exact ledger into the tier paper as an evaluation protocol | ~80% | 0 (unless gate F1 below passes) |
| SEA/FORQ | **KILL as a novelty claim**; keep as instrumentation/ablation arm only | ~80% | 0 extra |
| CNRG | **KILL** | ~75–80%, plus negative internal pilot | 0 |

---

## 1. SDV-KV — KILL

**What the prior art already covers**
- **The mechanism is generic error feedback (gate G2).** First-order sigma-delta goes back to Daubechies–DeVore 2003 and Güntürk 2003 (cited in arXiv 2607.23390 §2.3). Error feedback along *time* on a decode-time memory already exists in arXiv 2611.38968, applied to the recurrent state (`hybridquant` @5032cac, hooks.py "Error feedback (state only)"), and in arXiv 2609.04490 (GRU state write-back). Along *depth*, with an explicit telescoping carry, it is arXiv 2607.23390 Thm 8. Inside attention, along tiles, it is the TDCommons #10659 sigma-delta for FP8 score tiles.
- **The "TV bound" is the classical sigma-delta reconstruction bound with the attention weights as the filter.** Σ_t a_t(q_t − v_t) = Σ_t (a_{t+1} − a_t) e_t + boundary terms, so the error is at most (TV(a) + a_T)·max‖e‖. This is a one-line instantiation of textbook first-order sigma-delta, not a new theorem.
- **What is genuinely absent from the literature we found** is EF along the token axis of the *V cache* with that attention-TV reading. That is a setting transfer, worth about 25–30% of the claimed contribution.

**The idea also has a structural weakness (our derivation, consistent with the internal data)**
- **Expected error ratio.** Under the standard white-error model, RTN gives E‖err‖² = σ²‖a‖², and first-order EF gives about σ_e²‖Da‖² = σ_e²·2‖a‖²(1 − ρ₁), with ρ₁ = Σ_t a_t a_{t+1} / ‖a‖². **EF helps only if ρ₁ > 1/2** (smooth attention over adjacent tokens). It doubles the error variance when attention is spiky (ρ₁ ≈ 0).
- **The gain lands where the error is not.** The RTN error is weighted by ‖a‖², so it is dominated by concentrated heads (sinks, retrieval, recent tokens), which are exactly the low-ρ₁ heads. Diffuse heads, where EF could help, already have tiny ‖a‖².
- **The worst-case bound is no better.** TV(a) ≤ 2 for any probability vector, so the worst-case bound (up to 2·max‖e‖) is up to twice RTN's worst case (max‖ε‖).
- **Overload breaks the bound at 2 bits.** With per-token min–max scales there is no headroom for the carry: v_t + e_{t−1} overloads, max‖e‖ is no longer ≤ Δ/2, and the bound fails. This is why the internal "clipped" variant `sdc` was needed.

**Internal evidence**
- `KV_SD_MECHANISM.md`, Qwen3-1.7B, 2-bit V, WikiText-2 (146×2048): sd 9.57, sdc 9.56, per-token **9.52**, FP 9.39. EF did not win.
- `HANDOFF.md` §3.12: V quantization at 2 bit costs only about +0.01–0.02 nats, so the total headroom is tiny.
- Keeping K in BF16 makes the KV footprint about 9+ bits/element. At equal bytes, SDV-KV must beat KIVI-style K4V4 or K8V2 splits (A2 in the code audit), which RTN V already does well. KIVI §3 chose per-token V precisely to "confine the error inside each individual token".

**Residual novelty claim that survives (narrow; not a GPU direction).** *"First-order token-axis noise shaping of a softmax-read memory reduces read-out error iff the attention lag-1 autocorrelation ρ₁ > 1/2. Real LLM attention violates this where the error mass is, and on keys EF additionally fails through score-tail hijack (internal sd_mech2)."* This fits as a short negative-analysis subsection of a KV paper.

**Falsifying experiment (CPU-only, ≤ 2 h, reuse the internal post-RoPE q/k/v dumps of sd_mech2 or a fresh Qwen3-0.6B prefill):**
1. For every (layer, head, query), compute ρ₁ and ‖a‖². Predict R = Σ w·2(1 − ρ₁) with w ∝ ‖a‖² (the RTN-error share).
2. Measure the realized ratio ‖Σ a_t ε_t^{SD}‖ / ‖Σ a_t ε_t^{RTN}‖ for 2-bit per-token V at matched scales.
3. **Revival rule.** Re-open SDV-KV for GPU only if the measured ratio is ≤ 0.8 on more than 50% of the RTN-error mass **and** a single-model PPL check beats per-token V by more than the internal seed noise at equal total KV bytes against KIVI K4V2. Otherwise it stays killed.

---

## 2. FRHTQ — KILL as a standalone direction; ADJUST into a protocol for the tier paper

**What the prior art already covers (≈80%)**
- **Intel AutoRound AutoScheme / SignRoundV2** (arXiv 2512.04746; code @5e39588, updated 2026-12-11) does measured per-layer DeltaLoss, then a **DP over legal deployable schemes including MXFP4/6/8, NVFP4, INT and GGUF**, under a bit budget that counts scales (8-bit for MX/NV), zero-points, group padding and GGUF double-quant (`compute_layer_bits`). This is FRHTQ's core loop.
- **ExLlamaV2/EXL2** (@7dc12af) measures per-candidate error, uses an **exact bit ledger including scale_max, q_groups, q_scale, invperm and bias** (`qparams.total_bits`), and runs real kernels. Its solver is annealing.
- **Q-Palette** (2509.20214, @025f27f) solves an MCKP with measured err × sensitivity over kernel-backed quantizers, with both memory and latency constraints.
- **HIGGS** (2411.17525) gives DP-optimal per-layer selection with FLUTE kernels.
- **Q-Strata** (2608.30564) counts scale/zero-point overhead and solves the MCKP exactly with ILP.
- **HAWQ-V3** (2011.10680) uses an ILP with memory/latency constraints and real INT4/8 kernels.
- **SFMP, ScaleBITS and BALANCER** add hardware-aligned blocks, partial metadata accounting and kernels.
- **The internal tier line** (HANDOFF §1, §3) already does Fisher-weighted measured D-R curves, a byte ledger, a dual gap ≤ 1.9e-6 and a mixed kernel at parity. On optimality, FRHTQ restates our own method (gate G2: generic waterfilling/MP is not novelty).

**What is not covered:**
- (i) a budget on **serialized artifact bytes**: NVFP4 per-tensor FP32 scale, tile-multiple padding, permutation/g_idx sidecars and headers. No audited code counts these.
- (ii) **one plan mixing INT and FP4 families** with that exact ledger.
- (iii) **normalized regret against an exhaustive legal-plan oracle.**

Of these, (iii) is enumerable only at toy granularity. The internal PGRE/CNRG pilots already showed that calibration→dev transfer, not solver suboptimality, dominates regret. And (ii) is predicted null by internal HANDOFF §4.2: no gain at 4 bit, where FP4 tiers live, because E(b) falls about 4× per bit while metadata overhead is still paid.

**Residual novelty claim (measurement, not method).** *"Reported bpw of mixed-precision LLM quantizers understates serialized bytes by X, and this changes equal-byte rankings."* This is only publishable if X is material. It is otherwise a protocol section in the tier paper.

**Falsifying experiments:**
- **F1 (CPU, no GPU).** Recompute the exact serialized bytes (safetensors/GGUF/EXL2 file size minus non-linear tensors, per linear layer) for available checkpoints: internal tier artifacts, AutoRound mixed exports, EXL2, GPTQ-act-order (g_idx), SFMP's metadata case. If |reported − serialized| < 0.02 bpw for all, or no equal-byte ranking flips, there is no accounting paper and FRHTQ stays killed.
- **F2 (GPU, only if F1 passes and a Blackwell GPU with native FP4 is available).** Llama-3-8B and Qwen3-8B at 4.25 serialized bpw. Compare the best mixed {INT4-g128, MXFP4, NVFP4, INT8} plan against the best single legal format at identical serialized bytes. If the gain is < 0.01 nats NLL (the internal 4-bit tie level), kill permanently.

---

## 3. SEA/FORQ — KILL as a novelty claim (gate G1); keep as instrumentation only

**What the prior art already covers**
- **OnPTQ** (2609.36828): on-policy calibration with counterfactual short rollouts and a Decision–Consequence risk "combin[ing] current discrepancy with branch consequence". This is the branch-consequence weighting itself (~80% overlap).
- **Quantization Inflates Reasoning** (2606.25519): self-generated reasoning traces as calibration change token inflation (§7.2), plus the CTIR metric.
- RSQ (token importance) and OnQ/OPD/OnlineQAT come from the internal survey and were not re-read here.

**Internal evidence**
- HANDOFF §4.8: "FORQ null. Lợi ích đến từ miền dữ liệu, không từ cách chọn mẫu" (FORQ is null: the gain comes from the data domain, not from how samples are chosen).
- §15.5a: in-domain calibration moves GSM8K from 0.265 to about 0.72 regardless of weighting.
- SEA pilot: "mixed; không có robust advantage" (mixed; no robust advantage).

**Residual claim.** None as a method. What remains usable is the instrumentation: harmful/helpful flips, first-fork entropy, and CTIR, as diagnostics inside the tier/KV papers.

**Falsifying experiment (only if someone wants to revive it).** Qwen3-1.7B W3g128 on GSM8K, same in-domain calibration pool and same byte budget. Compare signed SEA/Fisher weighting against unweighted on-policy, OnPTQ-style DC-risk, and random/entropy/margin weights (C08 controls), with ≥ 3 seeds. If the signed-weighting gain over the best control has a 95% CI that includes 0, it stays killed.

---

## 4. CNRG — KILL

**What the prior art already covers**
- **Q-Strata** (2608.30564): its premise is that additive proxies miss inter-block coupling, so it optimizes the model-level objective directly.
- **MixQuant** (2607.23047): "a layer's sensitivity depends strongly on the bitwidths of its upstream layers".
- **2611.38968:** inter-memory errors are only "weakly super-additive".
- CoopQ/IMPQ: internal decision log D011 says these reduce CNRG novelty. That was not re-verified in this session.

**Internal evidence.** The pair proxy cut RMSE by about 34%, but dev allocation regret was **identical** (0.003926) to the additive proxy. Direct search with 15 queries did better (0.003758). The interaction model does not convert into allocation benefit.

**Residual claim.** None.

**Falsifier (if revived).** At equal model-evaluation budget, CNRG pair-proxy allocation against Q-Strata-style lazy greedy on model-level JSD (Llama-3-8B, {2,3,4} g128). If its dev regret is not lower beyond the CI, it stays killed.

---

## 5. Three most dangerous prior works (across all directions)
1. **Intel AutoRound AutoScheme / SignRoundV2 (arXiv 2512.04746, maintained code)** — already does measured-distortion DP over MXFP4/NVFP4/INT/GGUF with scale/zp-aware bits (FRHTQ). Runners-up: ExLlamaV2 (exact metadata ledger) and Q-Palette (MCKP over kernel-backed quantizers).
2. **OnPTQ (arXiv 2609.36828)** — on-policy calibration plus branch-consequence risk (SEA/FORQ).
3. **arXiv 2611.38968 (hybridquant)** — sequence-axis EF on a decode-time memory that explicitly leaves the KV cache on RTN because KV errors do not accumulate. Read with classical first-order sigma-delta theory, it reduces the SDV-KV contribution to a setting transfer.

## 6. Coverage limits (stated explicitly)
- **Full text read (HTML):** 2611.38968, 2607.23390 (partial; 380 kB, grepped), 2610.18139 (partial), 2609.04490 (partial), 2602.17698, 2602.01027, 2608.30564, 2509.20214, 2411.17525 (partial), 2512.04746 (partial), 2510.26771, 2603.04956 (partial), 2605.13768 (partial), 2609.36828 (partial), 2606.25519 (partial), 2402.02750 (partial), 2401.18079 (partial). The BALANCER IJCAI PDF was skimmed.
- **Abstract only:** HAWQ-V3, MixLLM, AMQ, GAMMA, RateQuant (partial), MixFP4, SDQ-LLM, WitCert, FP4-diagnosis 2603.08747.
- **Not read in this session:** Daubechies–DeVore, Güntürk, GPFQ, SPFQ, SQuat, CoopQ/IMPQ. Statements about these come from internal docs or standard theory and are flagged in the CSV.
- **Codes inspected:** hybridquant, KIVI, auto-round, exllamav2, Q-Palette, SFMP, BALANCER, plus the Q-Strata README. KVQuant and AMQ were cloned but not audited.
- **Search channel:** arXiv API, web search, arXiv HTML. OpenReview and ACL Anthology were not searched separately.
- **arXiv IDs:** all IDs above were resolved through the arXiv API in this session, except the classical/GPFQ/SPFQ citations and the IJCAI/TDCommons items, whose URLs are given.
