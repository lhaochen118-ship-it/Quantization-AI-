# F2 results — byte-exact Pareto (Llama-3.1-8B-Instruct)

| name | nominal | linear bpw | whole bpw | PPL wiki | PPL c4 | KL c4 | top-1 c4 |
|---|---|---|---|---|---|---|---|
| aqlm-2x8 | 2 | 2.005 | 3.837 | 10.289 | 15.908 | 0.3833 | 0.7361 |
| aqlm-1x16 | 2 | 2.272 | 4.069 | 9.324 | 14.870 | 0.3103 | 0.7655 |
| autoround-2b | 2 | 2.568 | 4.326 | 2101.953 | 3318.517 | 5.6941 | 0.1871 |
| gguf-IQ2_M | 2 | 2.696 | 2.929 | 9.071 | 14.957 | 0.3253 | 0.7421 |
| gguf-Q2_K | 2 | 2.942 | 3.159 | 9.371 | 15.395 | 0.3638 | 0.7238 |
| gguf-Q3_K_M | 3 | 3.844 | 3.996 | 7.511 | 12.246 | 0.0864 | 0.8657 |
| bnb-nf4 | 4 | 4.127 | 5.681 | 7.423 | 12.085 | 0.0719 | 0.8772 |
| awq-hq | 4 | 4.156 | 5.706 | 7.390 | 12.124 | 0.0666 | 0.8820 |
| autoround-4b | 4 | 4.162 | 5.711 | 7.376 | 12.229 | 0.0704 | 0.8824 |
| gptq-mc | 4 | 4.162 | 5.711 | 7.715 | 12.681 | 0.1206 | 0.8511 |
| gptq-hq | 4 | 4.165 | 5.714 | 7.355 | 12.237 | 0.0883 | 0.8731 |
| mxfp4-fpq | 4 | 4.251 | 5.789 | 7.512 | 12.303 | 0.0877 | 0.8659 |
| gguf-IQ4_XS | 4 | 4.274 | 4.423 | 7.228 | 11.764 | 0.0356 | 0.9120 |
| bnb-dyn | 4 | 4.427 | 5.942 | 7.393 | 11.988 | 0.0596 | 0.8852 |
| nvfp4-nv | 4 | 4.500 | 6.005 | 7.390 | 12.063 | 0.0682 | 0.8797 |
| nvfp4-rh | 4 | 4.500 | 6.005 | 7.317 | 11.895 | 0.0577 | 0.8898 |
| hqq-g64 | 4 | 4.500 | 6.005 | 7.451 | 12.100 | 0.0759 | 0.8722 |
| gguf-Q4_K_S | 4 | 4.536 | 4.667 | 7.200 | 11.676 | 0.0311 | 0.9173 |
| gguf-Q4_K_M | 4 | 4.798 | 4.894 | 7.202 | 11.671 | 0.0275 | 0.9229 |
| bf16 | 16 | 16.000 | 16.000 | 7.040 | 11.363 |  |  |

## Flips (preregistered definition, both datasets): 5

- lin: nominal winner **nvfp4-nv** loses byte-matched to **awq-hq** by {'wiki': 1.39, 'c4': 1.25}% PPL
- lin: nominal winner **nvfp4-nv** loses byte-matched to **bnb-nf4** by {'wiki': 1.2, 'c4': 1.85}% PPL
- lin: nominal winner **bnb-dyn** loses byte-matched to **bnb-nf4** by {'wiki': 1.15, 'c4': 1.01}% PPL
- lin: nominal winner **aqlm-1x16** loses byte-matched to **gguf-Q2_K** by {'wiki': 8.72, 'c4': 4.5}% PPL
- whole: nominal winner **aqlm-1x16** loses byte-matched to **gguf-Q2_K** by {'wiki': 24.95, 'c4': 22.26}% PPL

G-A: PASS

## Reading (honest; analysis rule fixed before results in D-V2-15)
- **G-A passes on the letter of the rule: 5 flips.** On inspection:
  1. **AQLM-1x16 ↔ Q2_K (both axes) is an artifact of the rule.** The GGUF reference ladder is not monotone at 2 bits: IQ2_M, with fewer bytes, beats Q2_K. Linear extrapolation below 2.70 bpw therefore predicts an over-optimistic PPL and penalises AQLM. Not counted for any claim.
  2. **Three linear-axis flips inside the 4-bit group:**
     - nvfp4-nv loses byte-matched to AWQ (by 1.3–1.4%) and to bnb-nf4 (1.2–1.9%);
     - unsloth-dynamic bnb loses byte-matched to plain bnb-nf4 (1.0–1.2%).
     
     They are real by the rule but **small (1–2%) and close to the noise between releases**. The two NVFP4 releases of the same format differ by 1.0% (wiki) and 1.4% (c4) themselves. They do not support a strong paper claim.
- **The clear finding is the Pareto front itself:**
  - GGUF k/i-quants (IQ4_XS, Q4_K_S, Q4_K_M) beat every HF "4-bit" checkpoint in PPL (7.20–7.23 vs 7.32–7.72 wiki), KL (0.03 vs 0.06–0.12) and top-1 agreement.
  - On the whole-model axis they also use 1.1–1.6 fewer bpw.
  - Their linear cost is 4.27–4.80 bpw, i.e. they buy quality with mixed precision. The nominal label "4-bit" hides a 0.8 bpw linear spread and a 1.6 bpw whole-model spread. That is exactly what F1 measured.
- **Suspected dequantizer bug, excluded:** autoround-2b gives PPL 2102. The layer-0 check passed (rel 0.37, cos 0.93), so the fault is probably elsewhere in that checkpoint (a different packing or group layout in some layers). It needs a per-layer check before any 2-bit AutoRound statement.
- **Verdict for direction A:** byte-exact reporting matters (F1 + front). But ranking flips among algorithms at matched linear bytes are small, so A is worth a **protocol/benchmark section plus the open tool**, not a standalone method paper. This matches the W0-02 expectation.
