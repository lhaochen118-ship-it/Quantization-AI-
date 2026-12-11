# V17.5 CKVC: Novelty Analysis

Companion to LITERATURE_REVIEW.md (same folder). It uses the same notation: A = softmax(QKᵀ),
B = softmax(QK̂ᵀ), R = (A − B)V, ΔV = V̂ − V, and output error = BΔV − R (tile-restricted: B_T ΔV_T − R).
Verdict up front: **the CKVC core is not done in any paper we found.** Its objective, however, is algebraically
identical to Attention Matching's value refit (Zweiger et al., ICML 2026, §3.2). The contribution therefore has to
be framed as *a constrained, causal, same-bytes specialisation plus a ceiling/transfer study*, not as a new
objective.

## 1. Method matrix

Legend: Y = yes, N = no, P = partial or different form. "K-error→V comp." means value-side parameters are fit to
cancel output error caused by key perturbation. "Causal proxies" means fitting queries are available at write
time (no future/oracle queries). "Same bytes" means no extra stored bytes/tokens/rank/bits beyond the base
quantized cache.

| Paper | Fixed grid (scales/zeros fixed) | Code-level choice | K-error→V comp. | Causal proxies | Guard / refuse | Same bytes | Streaming (closed tiles) |
|---|---|---|---|---|---|---|---|
| AM, Zweiger 2026 | N (BF16 latent) | N (continuous C_v) | **P**: C_v LS-fit cancels key-subset/β error (§3.2) | P: repeat-prefill/self-study reference queries, offline | N | N (fewer tokens + β) | N (one-shot; online is App. F.3 prelim.) |
| KV-Surgeon 2026 | N | N (continuous; OBS updates) | **P**: compensation of deletions (Eqs. 11-14) | P: repeat-pass/self-study calibration | N (mild-compaction fallback is for cost) | N | N (offline) |
| HeadQ (withdrawn) | Y (base) | N | N (key logit side-code; A² V policy) | Y (query-PCA from calibration) | N | N (rq side bits) | Y (cache write) |
| OptR 2026 | Y (INT2 g128) | N (RTN; learned rotations) | N: V loss is ‖Σp̂^K ΔV‖, R excluded (Eq. 15) | P: offline GPQA traces | P (held-out rotation selection) | Y (≈; rotations absorbed) | Y |
| AATC 2026 | N (allocated bits/channel) | N | N: assumes K/V errors independent (Asm. 1) | P: calibration stats | N | Y (global budget) | Y |
| Calver 2026 | Y (B=16 closed blocks) | N | N: additive bound E_key+E_val | N: uses actual current query at read | **Y** (fallback ladder) | N (FP16 originals in RAM) | Y |
| Local Affine 2026 | Y (study) | N | N | P (coordinate selection only) | N | Y/P (bias known) | Y ("sealed") |
| Online compaction 2026 | N | N | P (AM V-refit) | **Y** vs delayed-future, compared | N | N | Y (frozen turns) |
| PN-Mix 2026 | P (mixed bits) | N | N | Y (prefill) | N | ≈ (2.26 bits) | Y |
| KIVI 2024 | Y | N (RTN) | N | N/A | N | baseline | Y |
| KVQuant 2024 | P (non-uniform types) | N (nearest level) | N | P (offline Fisher) | N | N (sparse outliers) | Y |
| **SQuat 2025** | **Y** | **Y** (sequential GPTQ-like) | N (K residual ⟂ query subspace; V plain) | **Y** (prompt query SVD) | N | **Y** | **Y** |
| Argus 2026 | N (VQ codebooks) | N at runtime (nearest codeword) | P (joint K/V codebook fit, offline) | P (offline windows) | P (accept/reject trial steps) | N (FP16 anchors) | Y |
| CATR 2026 | Y | N (block membership) | N (values fixed) | Y (prefill) | N | Y | P |
| Jensen corr. (Tuncer) 2026 | Y | N | N (analytic logit bias) | N/A (current q norm) | N | Y | Y |
| KVLinC 2025 | Y | N | P (K error via trained adapters, not V) | P (trained) | N | N (adapters + state) | Y |
| **CKVC (ours)** | **Y** | **Y** (±1 V codes) | **Y** | **Y** | **Y** | **Y** | **Y** |

No row other than CKVC has Y in both "code-level" and "K-error→V comp.". SQuat is the only other row with
Y in fixed grid, code-level, causal proxies, same bytes and streaming, but it works on keys.

## 2. Closest prior art (ranked)

1. **Attention Matching value refit (Zweiger et al. 2026, §3.2; reused in Liu et al. 2026 Eq. 7; KV-Surgeon
   final refit).** With t = T, C_k = K̂, β = 0: X = B, Y = AV, and ‖XC_v − Y‖² = ‖B(V + ΔV) − AV‖² = ‖BΔV − R‖².
   **This is exactly the CKVC objective, solved over ℝ instead of the legal code lattice.** The continuous
   optimum ΔV* = B⁺R is the upper bound on what CKVC can achieve. CKVC's ceiling ρ = ‖BB⁺R‖²/‖R‖² is the R² of
   AM's value fit applied to quantization error. *Similarity: identical loss, reference-query proxies, and the
   value side compensates the key side. Difference: AM changes the key set (subset + β), produces arbitrary
   real values (extra bytes are irrelevant because the cache shrinks), and is one-shot and offline. CKVC keeps
   all tokens, fixed KIVI scales and zeros, and integer codes within ±1 of RTN, and runs per closed tile under a
   causality constraint.*
2. **SQuat (2503.24358).** Fixed-grid, element-sequential code selection with closed-form updates of the
   not-yet-quantized coordinates, using a prompt-query subspace (a causal proxy), same bytes, streaming. *Difference:
   keys only. The objective is linear in the logit (Q̂ΔK = 0); it does not pass through softmax and does not use
   values. It is the natural "fix keys directly" alternative CKVC must beat or combine with.*
3. **KV-Surgeon (2610.25933).** OBS/GPTQ-style compensation over a shared Gram matrix (Eqs. 10-14), which is the
   algorithmic template for greedy ±1 code moves under BᵀB.
4. **OptR (2608.02691).** Sequential K-then-V calibration under the quantized-key attention p̂^K. Its value loss
   (Eq. 15) is ‖B ΔV‖², i.e. CKVC's loss **with R dropped**. This is the most precise "nearest miss": OptR
   computes the right B but does not target R.
5. **Argus (2611.10511).** Joint K/V codebook calibration on attention output, explicitly motivated by the cross
   term. It works at codec-parameter level offline, with nearest-codeword selection at runtime.
6. **AATC (2608.14191).** Provides the theoretical foil: under independent K/V noise the cross term vanishes and
   "no cross-term coupling" exists (§IV-B). CKVC's claim is that, with ΔV chosen *conditioned* on ΔK, the cross
   term −2⟨BΔV, R⟩ can be made strictly negative at zero rate.

## 3. What is genuinely not covered (candidate contributions)

C1. **Discrete, rate-free value compensation of key error.** Choosing V̂ codes on the *fixed* KIVI grid
(scales and zeros untouched, |c − c_RTN| ≤ 1) to minimise ‖B_TΔV_T − R‖² was not found. Every value-refit paper
uses continuous values (and changes the cache format through compaction). Every code-level paper (SQuat) works on
keys with a linear logit criterion. This is an integer least-squares problem (CVP-like) with box constraints that
come from the affine range, which no paper above poses for KV.

C2. **Projection ceiling as a measured quantity for quantization.** ρ = ‖BB⁺R‖²/‖R‖² (continuous ceiling),
together with the achieved discrete fraction and the ±1 lattice gap. AM, KV-Surgeon and the online study report
downstream accuracy, not "how much of key error lies in the span reachable by value changes". Measuring ρ per
layer, head, tile and attention-entropy bin is new as an *analysis*, though as noted below, ρ itself is a
least-squares R².

C3. **Strict causal-proxy protocol at tile close, evaluated on true future queries.** Proxy families (prefix
queries evaluated counterfactually against the cache, a frozen train-set query dictionary, key-direction probes),
always scored on held-out future decode queries. Liu et al. 2026 compare proxies for compaction (boundary,
repeat-prefill, delayed future); nobody does this for quantization-code selection. The transfer gap
(fit-proxy gain versus future-query gain) is the central scientific measurement.

C4. **A refusal guard at zero bytes.** Calver's guard needs FP16 originals and the actual query. WitCert meters
at runtime. Argus's accept/reject is offline. A write-time guard that reverts to RTN when proxy-held-out gain is
not positive (or ρ is low, or attention is sharp) is not covered.

C5. **Failure characterisation.** When value compensation *cannot* work: sharp or retrieval rows where B is
near one-hot and key error causes route flips (HeadQ §6 and Calver §6 report route-flip/ranking failures, but
neither studies compensability), and proxy distribution shift (Liu et al. §4.3 show AM's refit can be
worse than eviction under imperfect proxies). A negative-result map for this is new.

## 4. What would be renaming (claims to avoid)

- "We introduce an attention-output-matching objective for value cache." **No:** this is AM Eq. 1/Eq. 3 (Zweiger
  §3.2), Liu et al. Eq. 7, and the KV-Surgeon refit (Alg. 1 line 22).
- "We decompose attention-output error into key-induced and value-induced terms." **No:** OptR Eq. 8 (exact),
  Argus §3.2, AATC Theorem 1, Calver Eq. 4, HeadQ §3. The identity BΔV − R is a restatement.
- "Query-aware / attention-aware KV quantization." **No:** SQuat, HeadQ, PN-Mix, MixKVQ, AATC, OSCAR, NOVA-KV, CATR.
- "Using prefix/prompt queries as proxies for future queries." **No:** SQuat (§3.2, prompt subspace), PN-Mix
  (§4.3), CATR (prefill), HeadQ (calibration PCA), AM/KV-Surgeon (repeat-prefill), Liu et al. (boundary queries).
- "Projection ceiling ρ" as a *new concept*. It is the coefficient of determination of the least-squares value fit
  that AM already solves. Present it as a diagnostic that is new *for quantization*, citing AM.
- "GPTQ for the KV cache." SQuat already runs a GPTQ/OBS-type sequential rounding on KV (keys). Say "GPTQ-style
  value-code selection driven by key error".
- "Closed-tile fixed-scale quantization." This is Calver §2.3 (B = 16 blocks, never-updated scales), Local Affine
  "sealed" reconstructions, and the KIVI residual flush.
- "Runtime guard / fallback." Calver §3.4, WitCert. Claim only "a zero-byte, write-time refusal rule".

## 5. Reviewer objections to pre-empt (with the experiment that answers each)

O1. *"This is AM's value refit restricted to a lattice; trivially worse than AM."*
→ Answer: different setting (no compaction, same bytes, fixed grid). Report the continuous optimum (B⁺R, an
unachievable oracle at these bytes), the ±1-lattice optimum (small tiles by exhaustive/ILP), and the greedy
CKVC result, and show the lattice gap. Cite Zweiger §3.2 prominently, not in a footnote.

O2. *"Why not fix the keys directly? SQuat/legal K-codes reduce R at the source."*
→ A mandatory ablation: (i) SQuat-style K-code selection alone, (ii) CKVC V-codes alone, (iii) both, all at
identical bytes. If (i) dominates, CKVC is only an add-on. Also compare against Jensen bias correction (Tuncer
2605.26266), CATR regrouping, and OptR-style centring/rotation, since all are zero-byte key-side fixes.

O3. *"ρ is small; ±1 codes have too little authority."* Per-token value groups of 32 give each code move a size
of one quantization step (Δ_V). R is driven by the key step Δ_K and attention sharpness. → Report the ρ and
achieved-fraction distributions by layer, head, bit-width (2/3/4) and attention entropy, not means only. State the
bit-widths where the effect vanishes (likely 4-bit, where R is tiny; cf. Local Affine §2.2 "Value penalties
remain small" at 4 bits).

O4. *"Overfitting to proxies; future queries differ."* Liu et al. (2608.00902 §4.3): AM's refit "provides limited
benefit when the available proxy queries imperfectly represent how the cache will later be used", and TE was more
robust. HeadQ §8: the static query basis goes stale. → Always report fit-set gain versus held-out-future gain;
include a shuffled/random-proxy control (AM's random-vectors control, Zweiger §3.1); show the guard's refusal rate
and the post-guard worst case.

O5. *"Retrieval/sharp heads: compensation is impossible or harmful."* When B is near one-hot and key error flips the
argmax (route flip), R ≈ v_wrong − v_right lies on tokens with B ≈ 0 or 1. Changing V on the wrongly attended
token corrupts it for every other query. → Stratify by max-attention and by top-1 flip; run NIAH/RULER-type
retrieval; show the guard refuses there. Cite HeadQ §6 and Calver §6.1 for route-flip failure modes.

O6. *"Raising value MSE on purpose hurts other queries / later layers."* → Report value MSE increase,
off-proxy query error, and end-to-end PPL/accuracy. Local Affine (Abstract) warns "local reconstruction error and
attention divergence can improve while prediction loss worsens".

O7. *"Causality leakage."* Counterfactual prefix queries must use only positions ≤ tile-close time. The
train-set dictionary must be frozen before evaluation and disjoint from the evaluation data. → Publish the
audit: timestamps of every query row used, and a test that randomises the future suffix and leaves codes unchanged.

O8. *"Softmax normaliser coupling."* B depends on the full cache (other tiles, future tokens change the
denominator). R measured at tile close is not R at decode time. → Define B and R with the proxy's full visible
context; measure the drift of R between close-time and decode-time; relate this to AM's mass-matching argument
(Zweiger §2, App. A.2).

O9. *"GQA / multiple query heads share one V."* → Stack the proxy rows of all query heads in the group (as
OptR/PN-Mix do for GQA); report per-group ρ.

O10. *"Cost at tile close."* Per tile and KV head: build B (n_q × 64), R (n_q × d), plus a greedy integer search.
→ Report ms per tile and overlap with decode. Note that KV-Surgeon/AM spend seconds to minutes offline. CKVC
must be cheap enough to stream.

O11. *"Endpoint/clamp effects."* Affine V codes at 0 or 2^b − 1 cannot move outward. The tile's min/max tokens
define the scale. → Report the fraction of blocked moves. Note that scales/zeros stay fixed by construction (no
metadata change).

O12. *"Gain is within noise at the downstream level."* → Use paired tests over seeds and prompts, as KV-Surgeon
(5 seeds) and Calver (McNemar) do. Pre-register the primary metric.

O13. *"Citing a withdrawn paper."* HeadQ v3 is withdrawn for "ethical concerns". → Cite only for context, never as
support, or omit.

## 6. Verdict

- **Is the CKVC core already published?** Not in the arXiv/PMLR literature examined (as of 2026-12-11).
  No paper selects legal-grid value codes to cancel key-quantization-induced output error using causal proxy
  queries at the same bytes.
- **Closest paper:** Zweiger et al., ICML 2026 (Attention Matching), §3.2. Its least-squares value fit is
  *the same objective*, solved continuously for compaction. Second: SQuat (legal-grid, causal-proxy, GPTQ-like
  code selection, but on keys). Nearest miss: OptR Eq. 15 (value fit under B without R).
- **Defensible novelty:** (C1) a discrete, zero-rate, fixed-grid realisation; (C2) the ceiling/lattice-gap
  measurement for quantization; (C3) a strict causal protocol scored on true future queries; (C4) a zero-byte
  write-time guard; (C5) a failure map (sharp heads, shift). The paper must say up front that the objective is
  AM's.
- **Main risk:** O2 (key-side zero-byte fixes may dominate) and O4 (proxy transfer, which Liu et al. already
  found to be fragile for continuous refits).
