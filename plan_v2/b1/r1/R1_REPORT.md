# R1 — replication of the hybrid dither gain (preregistered D-V2-17)

| model | config | dataset | fp | RTN | dither (3 seeds) | Δ% | Δ/σ |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | K16V2 | wiki | 11.811 | 16.616 | 15.090 ± 0.223 | -9.19 | -6.9 |
| Qwen3.5-2B | K16V2 | c4 | 17.464 | 23.224 | 22.050 ± 0.234 | -5.05 | -5.0 |
| Qwen3.5-2B | K2V2 | wiki | 11.811 | 17.970 | 16.376 ± 0.316 | -8.87 | -5.0 |
| Qwen3.5-2B | K2V2 | c4 | 17.464 | 24.693 | 23.884 ± 0.461 | -3.28 | -1.8 |
| Qwen3.5-2B | K3V3 | wiki | 11.811 | 12.473 | 12.382 ± 0.077 | -0.73 | -1.2 |
| Qwen3.5-2B | K3V3 | c4 | 17.464 | 18.320 | 18.205 ± 0.096 | -0.63 | -1.2 |
| Qwen3.5-9B | K16V2 | wiki | 7.761 | 9.013 | 8.477 ± 0.065 | -5.95 | -8.2 |
| Qwen3.5-9B | K16V2 | c4 | 12.033 | 13.380 | 12.845 ± 0.008 | -3.99 | -68.6 |
| Qwen3.5-9B | K2V2 | wiki | 7.761 | 9.394 | 8.807 ± 0.056 | -6.25 | -10.5 |
| Qwen3.5-9B | K2V2 | c4 | 12.033 | 13.743 | 13.173 ± 0.009 | -4.15 | -61.3 |
| Qwen3.5-9B | K3V3 | wiki | 7.761 | 7.990 | 7.924 ± 0.013 | -0.83 | -5.2 |
| Qwen3.5-9B | K3V3 | c4 | 12.033 | 12.273 | 12.212 ± 0.004 | -0.50 | -17.0 |

Gate (K16V2, both datasets, both models, dither < RTN − 2σ): {'Qwen3.5-2B': [True, True], 'Qwen3.5-9B': [True, True]} → **R1: PASS**

## Reading
- Gap to FP closed by zero-storage dither at 2-bit V (K16V2):
  - Qwen3.5-2B: 31.8% on wiki, 20.4% on c4.
  - Qwen3.5-4B (B1): 46% on wiki, 43% on c4 (corrected 2026-12-13; exact 46.1% / 43.5%).
  - Qwen3.5-9B: 42.8% on wiki, 39.7% on c4.
- Dense controls (Qwen3-1.7B, Llama-3.2-3B): no gain, which agrees with HyperQuant's mixed dither results on dense Llama-3.1-8B.
- The gain survives 2-bit keys (K2V2) and shrinks at 3 bits (−0.5 to −0.8%), as expected when step noise stops dominating.
- So the effect is a property of the **Qwen3.5 Gated-DeltaNet hybrid family**, not of one checkpoint. This is the lead for plan V3.
  - Next questions: why are V errors token-correlated in the hybrid's full-attention layers (B0: ρ_eff 2.0)?
  - Does it hold for other hybrids (Nemotron-H, Kimi-Linear, Mamba hybrids)?
  - What is the cost in a real cache (counter-based RNG on read) and the latency?
- Caveats:
  - Simulated quantization: all tokens are quantized and there is no full-precision residual window, unlike real KIVI. A real-cache check is needed.
  - Evaluated with 128 windows per dataset.
  - Prior-art check needed for "dither + hybrid KV": WitCert and HyperQuant use dither, but neither reports hybrid models.

## ρ_eff (B0, 2-bit V, RTN) vs PPL gap closed by dither (K16V2)
| model | ρ_eff V | heads > 1.5 | V read-out dither/RTN | gap closed wiki / c4 |
|---|---|---|---|---|
| Llama-3.2-3B (dense) | 1.05 | 2.7% | 0.997 | none (dither slightly worse) |
| Qwen3-1.7B (dense) | 1.05 | 2.7% | 0.962 | none (within seed noise) |
| Qwen3.5-2B (hybrid) | 1.74 | 16.7% | 0.735 | 32% / 20% |
| Qwen3.5-4B (hybrid) | 2.01 | 25% | 0.652 | 46% / 43% |
| Qwen3.5-9B (hybrid) | n/a (too large for CPU B0) | | | 43% / 40% |

The ordering is monotone across the 4 models with both measurements. That is 4 points, so it is suggestive, not a fitted law.
