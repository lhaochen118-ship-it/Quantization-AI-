# B1 — PPL with simulated KV quantization (KIVI layout), RTN vs position-seeded dither

PPL; dither = mean ± std over 3 seeds. ctx 2048, 128 windows each of WikiText-2 test and C4-val. Δ = dither − RTN.

| model | config | dataset | fp | RTN | dither | Δ | Δ/σ |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | K16V2 | wiki | 16.329 | 18.629 | 19.021 ± 0.618 | +0.391 | +0.6 |
| Qwen3-1.7B | K16V2 | c4 | 22.265 | 26.458 | 26.250 ± 0.406 | -0.207 | -0.5 |
| Qwen3-1.7B | K2V2 | wiki | 16.329 | 38.233 | 39.280 ± 3.362 | +1.046 | +0.3 |
| Qwen3-1.7B | K2V2 | c4 | 22.265 | 48.092 | 50.224 ± 0.587 | +2.133 | +3.6 |
| Qwen3-1.7B | K4V2 | wiki | 16.329 | 18.805 | 19.294 ± 0.715 | +0.489 | +0.7 |
| Qwen3-1.7B | K4V2 | c4 | 22.265 | 26.812 | 26.604 ± 0.342 | -0.208 | -0.6 |
| Qwen3-1.7B | K3V3 | wiki | 16.329 | 16.838 | 17.306 ± 0.400 | +0.468 | +1.2 |
| Qwen3-1.7B | K3V3 | c4 | 22.265 | 23.257 | 23.584 ± 0.156 | +0.327 | +2.1 |
| Qwen3-1.7B | K2V16 | wiki | 16.329 | 21.148 | 21.786 ± 0.796 | +0.638 | +0.8 |
| Qwen3-1.7B | K2V16 | c4 | 22.265 | 28.058 | 29.384 ± 0.324 | +1.326 | +4.1 |
| Llama-3.2-3B | K16V2 | wiki | 7.674 | 9.687 | 9.822 ± 0.055 | +0.135 | +2.4 |
| Llama-3.2-3B | K16V2 | c4 | 10.701 | 14.858 | 15.022 ± 0.118 | +0.164 | +1.4 |
| Llama-3.2-3B | K2V2 | wiki | 7.674 | 28.398 | 27.917 ± 1.793 | -0.481 | -0.3 |
| Llama-3.2-3B | K2V2 | c4 | 10.701 | 46.370 | 43.707 ± 1.833 | -2.663 | -1.5 |
| Llama-3.2-3B | K4V2 | wiki | 7.674 | 9.813 | 10.014 ± 0.069 | +0.202 | +2.9 |
| Llama-3.2-3B | K4V2 | c4 | 10.701 | 15.116 | 15.324 ± 0.122 | +0.207 | +1.7 |
| Llama-3.2-3B | K3V3 | wiki | 7.674 | 8.314 | 8.366 ± 0.012 | +0.052 | +4.2 |
| Llama-3.2-3B | K3V3 | c4 | 10.701 | 12.017 | 12.144 ± 0.034 | +0.127 | +3.8 |
| Llama-3.2-3B | K2V16 | wiki | 7.674 | 12.537 | 12.787 ± 0.285 | +0.249 | +0.9 |
| Llama-3.2-3B | K2V16 | c4 | 10.701 | 19.450 | 19.903 ± 0.654 | +0.453 | +0.7 |
| Qwen3.5-4B | K16V2 | wiki | 9.383 | 11.549 | 10.550 ± 0.067 | -0.999 | -14.8 |
| Qwen3.5-4B | K16V2 | c4 | 13.840 | 16.187 | 15.167 ± 0.028 | -1.020 | -36.2 |
| Qwen3.5-4B | K2V2 | wiki | 9.383 | 12.149 | 11.042 ± 0.124 | -1.107 | -8.9 |
| Qwen3.5-4B | K2V2 | c4 | 13.840 | 16.710 | 15.650 ± 0.045 | -1.060 | -23.4 |
| Qwen3.5-4B | K4V2 | wiki | 9.383 | 11.576 | 10.572 ± 0.066 | -1.004 | -15.2 |
| Qwen3.5-4B | K4V2 | c4 | 13.840 | 16.209 | 15.187 ± 0.033 | -1.023 | -30.8 |
| Qwen3.5-4B | K3V3 | wiki | 9.383 | 9.705 | 9.627 ± 0.023 | -0.078 | -3.3 |
| Qwen3.5-4B | K3V3 | c4 | 13.840 | 14.163 | 14.120 ± 0.007 | -0.043 | -5.8 |
| Qwen3.5-4B | K2V16 | wiki | 9.383 | 9.644 | 9.640 ± 0.008 | -0.004 | -0.5 |
| Qwen3.5-4B | K2V16 | c4 | 13.840 | 14.087 | 14.086 ± 0.008 | -0.001 | -0.2 |

## Gate G-B1

- Qwen3-1.7B: K16V2 dither beats RTN beyond 2σ on wiki/c4 = [False, False]; per-layer Spearman(gain, ρ_eff) = 0.077
- Llama-3.2-3B: K16V2 dither beats RTN beyond 2σ on wiki/c4 = [False, False]; per-layer Spearman(gain, ρ_eff) = 0.151
- Qwen3.5-4B: K16V2 dither beats RTN beyond 2σ on wiki/c4 = [True, True]; per-layer Spearman(gain, ρ_eff) = 0.476
- pooled Spearman over all attention layers = 0.170 (n = 64)
- models where dither wins on BOTH datasets: 1/3

**G-B1: FAIL**

## Reading (honest)
- **As a general law, direction B fails its preregistered gate.**
  - The read-out gains B0 measured on the dense transformers (Qwen3-1.7B −4%, Llama −0.3%) do not show up in PPL. Dither is within seed noise, or slightly worse.
  - Per-layer gain does not track per-layer ρ_eff: pooled Spearman is 0.17.
  - B3 (long-context law) depended on G-B1 and is **not run**. Direction B stops here at the GPU level.
- **One robust, model-specific positive: the hybrid Qwen3.5-4B.**
  - At 2-bit V (K in 16-bit), dither lowers PPL from 11.55 to 10.55 on WikiText-2 (−8.7%) and from 16.19 to 15.17 on C4 (−6.3%), 15–36σ beyond seed noise. This closes 46% (wiki) and 43% (c4; corrected 2026-12-13, exact 43.5%) of the gap to FP at **zero storage cost**.
  - The gain persists with 2-bit keys (K2V2: −9.1% wiki, −6.3% c4).
  - It matches B0: this is the only model with strongly correlated V error (ρ_eff 2.0, 25% of heads > 1.5).
  - Within that model the per-layer Spearman is 0.48, from only 8 attention layers. That is suggestive, not significant.
- What this supports is a narrow claim: "on the hybrid GDN model, V-cache quantization error is token-correlated, and zero-storage dither recovers about half the 2-bit V loss". It is not a general KV law. A follow-up would need more hybrid models (e.g. Qwen3.5-9B, other GDN/Mamba hybrids) before any paper claim. It is recorded as an open lead, not a result.
