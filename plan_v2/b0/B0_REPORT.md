# B0 — token correlation of KV quantization error (CPU, 0 GPU-h)

Kernel: `../kernels/b0_rho_eff.py`. 4 LongBench-dev docs (narrativeqa, gov_report, musique, passage_retrieval_en), ctx 4096, 256 queries per doc (last 128 positions + 128 random ones in the second half). fp32 on CPU.
- V is quantized per token, in groups of 128 along d.
- K is quantized per channel, over blocks of 128 tokens (KIVI layout).
- Dither is subtractive, regenerated from the position, so it stores nothing extra. 3 seeds.

ρ_eff = Σ‖Σ_t a_t e_t‖² / Σ Σ_t a_t²‖e_t‖². A value of 1 means errors are independent across tokens.
- Built-in check: dither gives ρ_eff = 1.000–1.007 everywhere, as theory requires.
- K-side check: the linearisation agrees with the exact softmax error (0.998 at 4 bits on the smoke test).

| Model (attn layers × KV heads) | bits | ρ_eff V (RTN) | heads V > 1.5 | ρ_eff K (RTN) | V read-out dither/RTN | K exact read-out dither/RTN |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (28×8) | 2 | 1.053 | 2.7% | 1.013 | **0.962 ± 0.001** | 1.13 ± 0.07 |
| | 3 | 1.005 | 0% | 1.000 | 1.004 ± 0.001 | 1.21 ± 0.06 |
| | 4 | 1.000 | 0% | 1.005 | 1.011 ± 0.002 | 1.23 ± 0.02 |
| Llama-3.2-3B (28×8) | 2 | 1.050 | 2.7% | 1.010 | **0.997 ± 0.000** | 1.10 ± 0.02 |
| | 3 | 1.004 | 0.9% | 1.006 | 0.993 ± 0.002 | 1.18 ± 0.03 |
| | 4 | 1.001 | 0.9% | 1.003 | 0.997 ± 0.002 | 1.22 ± 0.04 |
| Qwen3.5-4B hybrid (8×4) | 2 | **2.014** | **25%** | 1.017 | **0.652 ± 0.001** | 1.07 ± 0.05 |
| | 3 | 1.225 | 9.4% | 1.010 | 0.897 ± 0.001 | 1.08 ± 0.03 |
| | 4 | 1.048 | 3.1% | 0.991 | 0.989 ± 0.001 | 1.09 ± 0.04 |

## Gate G-B0 (preregistered in PLAN_V2): PASS
- (i) At least one model has ≥ 10% of heads with ρ_eff > 1.5: Qwen3.5-4B, 25%.
- (ii) Dither beats RTN by more than 2σ_seed on ≥ 2/3 models: V side, on all 3 models at 2 bits.

## What the data say (honest reading)
1. **Correlated V error is model-specific, not generic.**
   - The two dense transformers are near-independent (ρ_eff ≈ 1.05), so dither gains little: 4% and 0.3%.
   - The hybrid Qwen3.5-4B has strongly correlated V error, and dither removes 35% of the V read-out error at 2 bits.
   - The size of the gain follows ρ_eff across models, but not one-to-one at ρ ≈ 1.05: 1.7B gains more than Llama.
2. **K side: no correlation, and dither hurts the exact read-out by 7–23%.**
   - This kills the key branch as a method: C5a is not supported by B0.
   - B2 (exact correction for keys) is therefore **not run**. Its premise was that dither would help keys.
3. The effect fades with more bits (Qwen3.5-4B V: 0.65 → 0.90 → 0.99), as expected when step-size noise stops dominating.
4. **Open question for B1:** does the 35% read-out gain on Qwen3.5-4B become a PPL gain? Only 8 of its 32 layers are attention layers, and the V-side headroom may be small.
