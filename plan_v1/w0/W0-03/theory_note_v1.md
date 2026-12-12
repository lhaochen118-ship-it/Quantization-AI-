# W0-03 — Theory note: SDV-KV and FRHTQ (2026-12-12)

Numerical checks are in `proof_and_counterexample_tests.py` (numpy, seeds fixed; output in `run_stdout.txt`, `sdv_profiles.csv`, `frhtq_rcrit.csv`). **All 17 checks PASS.** Everything here is CPU/synthetic: it is **not** LLM evidence.

## A. SDV-KV (V-only, K in BF16, attention weights a fixed)

**Quantizer.** u_t = v_t + β e_{t-1}, q_t = Q_b(u_t), e_t = u_t − q_t, e_0 = 0. The per-token scale is computed on u_t, so |e_t| ≤ Δ_t/2 elementwise and **there is no saturation by construction**. (If the scale were computed on v_t alone, the carry could saturate; that variant is excluded.)

**Identity (β = 1).** q_t − v_t = e_{t−1} − e_t, so for one query
  err = Σ_{t=1}^{T} a_t (q_t − v_t) = Σ_{t=1}^{T−1} (a_{t+1} − a_t) e_t − a_T e_T.
Verified to 7e-14 relative error at 2/3/4 bits.

**Worst-case bound.** ‖err‖_∞ ≤ (TV(a) + a_T) · max_t ‖e_t‖_∞ with TV(a) = Σ|a_{t+1} − a_t|. Per-token RTN obeys ‖err‖_∞ ≤ max‖ε‖_∞ (Σ a_t = 1). SD therefore wins in the worst case only if TV(a) + a_T < 1.

**Average case (white-residual model, the one that predicts).** With uncorrelated residuals of variance σ²:
  E‖err_SD‖² / E‖err_RTN‖² = R = (Σ (a_{t+1} − a_t)² + a_T²) / Σ a_t² ≈ 2(1 − ρ₁) + a_T²/Σa²,
where ρ₁ = Σ a_t a_{t+1} / Σ a_t² is the lag-1 autocorrelation of the attention row. Measured SD/RTN error ratio vs √R (2/3/4 bits, 9 profiles):
- uniform 0.017–0.019 (pred 0.022); smooth 0.002–0.003; recency-exp 0.09–0.13 (pred 0.14); bimodal-broad ≈0.01: **large gains**;
- sink+uniform ≈1.00, sink+local 0.96–0.99: **no gain**;
- single spike 1.54–1.74 (pred 1.41), alternating 1.04–1.36, sparse Dirichlet 1.29–1.39: **SD worse**.
The sign of the effect was predicted correctly in 21/21 cases.

**Consequence for the gate.** Gate "≥20% lower error" ⇔ R ≤ 0.64 ⇔ ρ₁ ≳ 0.68. **The method only helps heads whose attention rows are smooth over the token axis.** Sink-dominated and local/sparse heads (most heads of real LLMs) get no gain or a loss. This matches the internal result that SD on V gave no PPL gain at 2 bits (`KV_SD_MECHANISM.md`).

**Leaky variant SDV-β (new, preregistered arm).** With carry factor β the error is Σ (β a_{t+1} − a_t) e_t − a_T e_T; minimizing the white-model variance gives β* = Σ a_t a_{t+1} / Σ a_{t+1}², ratio √(1 − ρ₁²) ≤ 1, **never worse than RTN in expectation**. Clip β ∈ [0, 1] (β > 1 amplifies the carry). In the sweep SDV-β is within 5% of min(RTN, SD) in 27/27 cases. For real models β must be one value per (layer, head), fitted on calibration queries (β* = E[Σ a_t a_{t+1}] / E[Σ a_{t+1}²] over queries), never on evaluation data.

**Causal multi-query detail.** Query s sees tokens 1..s: err_s = Σ_{t<s} (a_{s,t+1} − a_{s,t}) e_t − a_{s,s} e_s. The boundary term uses the **self/most-recent** attention a_{s,s}, which is usually large. A full-precision recent window of W tokens (KIVI-style residual) moves the boundary to t = s − W.

**Counterexamples / assumptions that fail (must be reported).**
1. Spiky or alternating attention → SD is worse (√2 for a single spike).
2. **Key quantization breaks "a fixed"**. EF on K inflates the positive tail of the score error (toy check: q99.9 tail ×2.16; real models: catastrophic PPL, internal). K must stay out of SDV.
3. Token order: the shuffled-order control loses the gain on smooth profiles (0.002 → ≈1.0), so any real-model gain must vanish under shuffling, otherwise it is not the sequence mechanism.
4. Storage: the codes cost exactly the same bytes as RTN. The carry is O(d) per head per live sequence (transient state, not stored per token), but it must be reset per request and copied on fork/beam (W1-02).
5. Prefill is a sequential scan over tokens. It cannot be parallelized exactly because rounding is nonlinear (QL-A12: 8× slowdown when looped per token). It can be vectorized over heads and channels.

**Status:** the identity and bound are valid. The bound is predictive only through ρ₁ (not TV alone). The claim is **narrowed** to: "error feedback along tokens reduces V-attention error exactly in heads with smooth attention (ρ₁ high); SDV-β is a safe per-head variant." W2-03 must first measure the ρ₁ distribution of real heads; it predicts the attainable gain before any end-to-end run.

## B. FRHTQ (finite-rate, exact-byte allocation)

**Problem.** min Σ_g w_g δ_g(b_g) s.t. Σ_g bytes_g(b_g) ≤ B, b_g ∈ legal tiers. This is a **multiple-choice knapsack** (MCKP): NP-hard in general, but exact by DP on a byte grid (bytes are multiples of a small unit) and near-exact by Lagrangian greedy on each group's lower convex hull. The duality gap is bounded by one group's jump.

**Exact bytes.** bytes = codes padded per group + fp16 scale + zero-points bit-packed. W4g128 = 4.156 bpw, not 4.0 (checked).

**Synthetic result (24 groups, t₄-distributed weights, measured RTN curves, `frhtq_rcrit.csv`).**
| eff. bpw | uniform | high-rate waterfilling rounded to tiers | Lagrangian hull greedy |
|---|---|---|---|
| 2.41 | +121% | 0% | 0% |
| 3.16 | +85% | +22% | 0% |
| 3.66 | +283% | +34% | +4.2% |
| 4.16 | +42% | +73% | +1.3% |
(regret vs exact DP; DP = exhaustive enumeration on a 4-group subset.)

**R_crit claim.** The prediction was that high-rate waterfilling fails below R_crit, where allocations fall under the minimum tier. Instead, its regret **grows with rate**, because of the coarse 4 → 8 tier gap, and is 0 where 37–50% of groups sit at the floor. **The phase-transition claim is not predictive → dropped** (plan gate).

**Consequence.** A textbook Lagrangian allocator on *measured* curves is already within 0–4% of the exact optimum. A ≥15% regret reduction is only possible against baselines that (i) use proxy rather than measured distortion, (ii) ignore real bytes, or (iii) use non-legal tiers. FRHTQ's residual contribution is therefore **measurement + exact byte parity + legal kernels**, not the optimizer. W0-02 must check whether ScaleBITS/SFMP/BALANCER already do (i)–(iii).

## Addendum (2026-12-12, after the tiny-model smoke run of the falsifier)
The white-residual model also assumes RTN errors are uncorrelated across tokens. When consecutive V vectors are nearly identical (a random tiny model; in real LLMs possibly repeated or sink-like tokens), per-token RTN errors are correlated and do not cancel, while SD's telescoping still cancels. In that case SD wins even with ρ₁ ≈ 0.4: tiny Qwen3 measured 0.62 against a white-model prediction of ≈ 1.1. **So ρ₁ alone does not decide.** The preregistered falsifier therefore uses the *measured* ratio, not the prediction.
