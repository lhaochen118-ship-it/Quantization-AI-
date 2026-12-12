# Novelty screen v2: C1–C5 (2026-12-12)

Scope: a fast screen of arXiv (2024 to Dec 2026, through the export.arxiv.org API and web search) plus GitHub code search. I did not re-search the works in the v1 matrix (`plan_v1/w0/W0-02/novelty_matrix_v1.csv`); I reused its findings. All arXiv ids below were checked against the arXiv API on 2026-12-12 and every one resolved. "Partial" means I read the HTML through WebFetch, which covered only the first ~100k characters of long papers; the remainder was not read. OpenReview was not searched separately, so venues are as reported by arXiv or web search and are unverified unless stated otherwise. Row-level evidence is in `novelty_screen_v2.csv`.

Gates I applied: generic mixed precision, error feedback, rotation, dither use and on-policy calibration do not count as novelty. A candidate with more than 70% overlap is killed.

| Cand. | Verdict | Overlap | Strongest prior |
|---|---|---|---|
| C1 token-decorrelated KV (seeded dither or rotation) | **ADJUST** (reframe as a correlation law, not a method) | ~60% | WitCert 2607.28699; HyperQuant 2606.23406 |
| C2 score-tail-aware key quant / hijack certificate | **KILL** (keep as a diagnostic inside C1) | ~75% | Quantized Keys Steal Attention 2605.26266; ZenMargin 2611.39144 |
| C3 fragility map of hybrid GDN/Mamba LLMs | **KILL** | ~80% | Why GDN Survives 4-Bit 2609.04098; LoReS 2611.01864 |
| C4 length growth of quantization error | **ADJUST** (merge into C1 as its length prediction) | ~60% | 2505.20276 (compounds) vs 2609.04098 (washes out) |
| C5a dither-exact Jensen correction for keys | **ADJUST** (key-side branch of C1) | ~65% | 2605.26266 Eq.12; WitCert |
| C5b | none found | – | – |

---

## C1. Zero-storage token-decorrelated KV quantization — ADJUST (~60%)

Closest works:
1. **WitCert, arXiv:2607.28699** (partial). It already implements the exact mechanism: zero-storage subtractive dither regenerated at read time from a Philox counter over (request, layer, KV head, token, channel). The paper says it switched the counter from position to cache slot (Sec.6.2.3). Differences from C1: dither is used to make a TV certificate valid, the certificate covers INT8 only (Q=127), and the cross-token argument is a per-token union bound, not averaging under attention (Sec.4.2, via fetch). Overlap on the mechanism is ~45%.
2. **HyperQuant, arXiv:2606.23406** (partial, plus code `hyperquant/kv_quant.py`). It already tests subtractive dither on the KV cache at 2.0 bps on Llama-3.1-8B-Instruct, with mixed results (Table 6, bf16 PPL 7.161): none 10.089 → dither 9.622; signs 9.896 → signs+dither 9.706; qjl 9.557 → qjl+dither 9.685, so dither hurts when combined with QJL. Its motivation is per-vector unbiasedness. The code says dither costs "~3 dB extra noise variance" and draws it fresh on each forward pass rather than seeding it by position. The part of the text I read contains no analysis of averaging across tokens. Overlap ~45%.
3. **AATC, arXiv:2608.14191** (abstract). It *assumes* white noise "that factor[s] across tokens". 2611.38968 Sec.4.2 also asserts that "KV errors are independent across tokens". C1's material is what happens when that assumption fails.
4. **TurboQuant 2504.19874, QJL 2406.03482, PolarQuant 2502.02617** (abstracts). These use rotations or projections that are shared across tokens. Their unbiasedness is over shared randomness, so similar tokens still get correlated errors. KIVI 2402.02750 argues per-token V quantization "confine[s] the error" but does not decorrelate it.
5. **ZenMargin, arXiv:2611.39144** (abstract). For keys, it names "strongly correlated score errors" along dominant key directions as a root cause, and fixes them with centering, Hadamard and a residual limb.

Killed as a method: "seeded dither on the KV cache" is prior art (WitCert, HyperQuant).

**Residual claim that survives:** a **token-correlation law** for KV quantization error. The attention read-out error is ‖Σ_t a_t e_t‖. RTN gives error ∝ Σa·√ρ̄ when errors are correlated across tokens, while seeded decorrelation gives ∝ ‖a‖₂. The quantity ρ_eff = ‖Σa_t e_t‖² / Σa_t²‖e_t‖² can be measured per head from a short calibration run. The claim is that it predicts:
- (i) when decorrelation helps;
- (ii) why HyperQuant's dither gain flips sign with QJL;
- (iii) how the error scales with context length (see C4).

The method part is narrowed to selective, per-head, zero-storage decorrelation at 2–4 bit for V, plus the key branch in C5a.

**Headroom warning.** The internal v1 row reports Qwen3-1.7B V at 2 bit with per-token RTN at PPL 9.52 against FP 9.39 (FP residual B=128). The V-side gain on that setup is therefore capped at about 0.13 PPL. The payoff has to come from settings where E2-type correlation is large.

**Falsifier (≤1 GPU-day):**
- On Qwen3-1.7B plus one Llama/SmolLM model, use 2/3-bit KIVI-style V at matched bits.
- Measure ρ_eff per (layer, head) with RTN.
- Kill if ρ_eff ≤ 1.5 in more than 90% of heads, or if position-seeded dither does not beat RTN by more than the seed noise (3 dither seeds).
- Also kill if the Spearman correlation between per-layer gain and per-layer ρ_eff is below 0.5.

## C2. Score-tail-aware key quantization / softmax-hijack certificate — KILL (~75%)

- **Quantized Keys Steal Attention, arXiv:2605.26266** (partial). It names the E1 phenomenon directly: "quantization noise inflates the contribution of cached keys … quantized keys … steal attention mass". It gives the exact correction b_i = Σ_c log(sinh α_c/α_c) (Eq.12) and uses the Taylor form in experiments. It covers video DiTs plus a small LLM diagnostic (Sec.5.4). It does not analyze the tail or max, and it uses RTN.
- **ZenMargin, 2611.39144**: "narrow score margins where modest 4-bit noise flips the winning key".
- **WitCert, 2607.28699**: a per-(layer, head, step) TV certificate, which is in effect the "hijack certificate". Sec.4.3 discusses a single token carrying the mass η.
- **NOVA-KV, 2608.04074**: key codes designed from attention-product distortion rather than MSE.
- **Older attention-aware KV work**: KVQuant 2401.18079, ZipCache 2405.14256, QAQ 2403.04643, MiKV 2402.18096, SKVQ 2405.06219, Lexico 2412.08890. I verified these titles only; I did not re-read them.

The only part that survives is a "max-over-keys tail" objective for codes. Its main use case is token-axis error feedback on keys, which is not a standard method and has an audience too narrow for a paper. Keep "attention mass on quantized keys" and "max_t q·e_t" as **diagnostics** inside C1 and C5a.

## C3. Quantization fragility map of hybrid linear-attention LLMs — KILL (~80%)

- **arXiv:2609.04098** (abstract). It runs NVFP4 W4A4 on all 496 linear layers of a 27B GDN hybrid (the abstract names it "Qwen3.8-27B", 48 GDN + 16 attention layers). It includes a four-part mechanism study: the gates are "the least sensitive" ("~11% GEMM error to ~2% output error"), the delta rule holds noise "at a flat plateau over 32K tokens", and the per-token cost "washes out with context".
- **LoReS, 2611.01864**: extra-state versus intra-state quantization on Qwen-3.5 9B, Nemotron-H 8B and Kimi-Linear. It finds that decayed recurrences have "weaker residual outlier channels".
- **LinQuant, 2610.39418**: seven invariances for INT8/INT4 recurrences on Nemotron-H, Qwen3.5 and Kimi Linear.
- **2611.38968**: per-layer state sensitivity is "concentrated in the first layer".
- **Quamba/Quamba2/MambaQuant/LightMamba** (2410.13229, 2503.22879, 2501.13484, 2502.15260). MambaQuant reports outliers "in gate projections, output projections".
- **Recurrent-state line**: 2610.15709, 2608.27513, 2609.38166, 2610.29545, 2610.39931.

What remains is sub-4-bit (W2/W3) weight-only per-component sensitivity on small Qwen3.5 models (0.8–4B). That is a measurement appendix, not a paper.

## C4. Length growth of quantization error — ADJUST (~60%), merge into C1

- **2505.20276** (abstract): 4-bit weight quantization drops "up to 59%" on inputs over 64K tokens. It is method- and model-dependent and offers no predictor.
- **2609.04098** (abstract): the opposite result on a GDN hybrid, where the 32K PPL gap "shrinks with position".
- **Q-ROAR, 2510.00028**: position-dependent logit noise specific to RoPE position interpolation plus PTQ, with diagnostics (interpolation pressure, tail inflation).
- **2402.18158**: from a search snippet only, not verified in the full text.
- **2406.06773**: a course report hypothesising that error accumulates.
- **Mix-Quant, 2605.20315**: prefill is tolerant, decode is fragile.

The literature therefore holds a live contradiction, compounding versus washing out, with no predictive account.

**Residual claim:** the C1 law predicts the sign and slope of ΔNLL(position) from short-context measurements. Decorrelated error scales with ‖a‖₂, which falls as attention spreads, so it washes out. The correlated part, ρ_eff·Σa, does not wash out.

**Falsifier:**
- Use 2 models × 3 quantizers (weight W4, KV2, KV2+dither).
- Fit the predictor from ρ_eff and the attention participation ratio at 2K tokens.
- Compare its predicted per-position ΔNLL slope with the measured slope at 8–32K.
- Kill if the Spearman correlation is below 0.5 or the sign is wrong in 2 or more of the 6 cells.

## C5a. Dither-exact Jensen/hijack correction for keys — ADJUST (~65%), key branch of C1

2605.26266 already derives the exact sinh correction, but only under the assumption "independent across channels … uniformly distributed" (Sec.4.1). Under RTN that assumption is approximate, so the authors use a Taylor form, which "can overcorrect at large noise" (App.A). WitCert notes that subtractive dither makes the noise uniform and independent of the input.

**Residual claim:** with position-seeded subtractive dither, the 2605.26266 correction becomes exact rather than approximate. The score-error tail then has a known bounded distribution, which closes the E1 hijack channel without any stored metadata. This has not been tested on text LLMs at 2–3-bit K.

**Falsifier (hours):**
- Use Qwen3-1.7B with 2/3-bit per-channel K, and compare:
  - RTN;
  - RTN + Taylor correction (2605.26266);
  - dither + exact correction.
- Metrics: PPL, attention mass on quantized keys, and max_t q·e_t.
- Kill if dither + exact correction is not better than RTN + Taylor by more than the seed noise.

## C5b

Within this budget I found no second gap that is clearly open, cheap to test, and adjacent to E1–E4. The E3 direction (calibration → deployment transfer) was left out because CellGuard already covers it.

## Recommended merged direction

One paper: **"Correlated vs. decorrelated KV quantization error: a measurable law for attention read-out and context length, with zero-storage seeded decorrelation."** It combines C1, C4 and C5a, with C2's metrics as diagnostics. Run the C1 ρ_eff falsifier first; it is the cheapest go/no-go.
