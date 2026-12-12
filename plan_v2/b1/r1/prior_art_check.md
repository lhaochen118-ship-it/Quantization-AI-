# Prior-art check: zero-storage dither on 2-bit V cache in GDN-hybrid LLMs (2026-12-12)

Claim checked: "Zero-storage (position-seeded, subtractive) dither on the 2-bit V cache gives large PPL
gains specifically on GDN-hybrid models (Qwen3.5), not on dense models. Explained by token-correlated
V read-out error (rho_eff ~2.0 on hybrid vs ~1.05 on dense)."

## Verdict
No published work found that reports this. Estimated overlap: **~15%**. The ingredients exist separately:
dither for KV (WitCert, HyperQuant, already known), dither for *recurrent* state in hybrids
(2609.39185), and "error that persists/correlates matters more than its size" (2611.11780, and the
recurrent-state papers). Nobody combines dither on the *attention V cache* with a hybrid-vs-dense
contrast or measures token correlation of KV error. The closest hybrid KV paper (2611.38968) in fact
*assumes* "KV errors are independent across tokens", which our rho_eff measurement contradicts.

## Search done
- arXiv export API (https), about 20 abstract queries: dither/dithered/stochastic rounding/randomized
  quantization x KV/value cache/attention/hybrid/linear attention/DeltaNet/Kimi/Nemotron-H/Jamba/correlated.
- Web search (2 queries, one extended). GitHub `gh search repos/code` for "dither kv cache",
  "dithered kv cache quantization", "subtractive dither quantization llm", "dither value cache": 0 relevant hits.
- All ids below resolved through the arXiv API on 2026-12-12.

## Closest works (new, not in the already-known list)
| id | what it does | overlap | read depth |
|---|---|---|---|
| 2609.39185 Low-Discrepancy Dither for Quantized Recurrent State Caches | Deterministic golden-ratio Weyl dither (no RNG, zero storage) beats SR and RTN for the **recurrent SSM state** (Mamba, Granite-4.0-H, Falcon-H1). Attention KV is not quantized. No dense comparison, no Qwen, no subtractive dither | Closest in method (zero-storage deterministic dither, hybrid models), but a different tensor (state, not V cache) and a different mechanism (feedback accumulation) | Abstract + first ~100k chars of the HTML, through a summarizing fetch (not read line by line) |
| 2611.38968 Joint KV + recurrent-state quant in hybrids (known) | Qwen3.5 0.8B-9B. RTN for KV. SR only in a state ablation (worst). States "KV errors are independent across tokens". No dense baseline | Same models and 2-bit KV regime. Its independence assumption is the opposite of our finding | Summarizing fetch of the HTML (targeted questions) |
| 2611.11780 Planners Exploit Deterministic Error: Dithered Low-Bit World Models | Says RTN error that *persists / is shared* hurts more than its magnitude. Dither removes it. Applies to world-model activations, not LLM KV | Conceptual analogue of the rho_eff explanation | Abstract only |
| 2609.30950 Low-Bit Recurrent States in Hybrid LMs; 2610.15709 Preserving Updates in Low-Bit Recurrent State Quant | Lag-one error correlation (up to 0.23) and "coherent" rounding errors across steps, but in the **recurrent state** | Token-correlated error idea, wrong tensor | Web-search snippet (2609.30950) / abstract (2610.15709) |
| 2604.12374 Nemotron 3 Super report | Uses FP16 + stochastic rounding for the SSM cache because RTN bias accumulates coherently | SR in a production hybrid, state only | Web-search snippet only |
| 2612.08134 Visual info in hybrid VLMs (Qwen3.5-0.8B) | KV and state "both robust to precision after reading" | Tangential | Abstract only |
| 2610.36950 DCKV | Learned KV codec for the attention layers of Qwen3.5-2B | Same KV-in-hybrid target, no dither | Abstract only |
| 2610.16289 Fast Quantized JL | Gaussian dithering inside randomized-Hadamard QJL for the KV cache (theory) | Dither and KV, but dense/theory and K-focused | Abstract only |

Nothing found on dither for KV in Qwen3-Next, Kimi-Linear, Nemotron-H or Jamba.

## What remains novel (as far as this search can tell)
1. Dither applied to the **attention V cache** of GDN hybrids, with a positive result (6-9% PPL at 2-bit V).
2. The **contrast between hybrid and dense models** (gain on Qwen3.5, none on Qwen3/Llama-3.2): not reported anywhere.
3. A **measured token correlation of V read-out error** (rho_eff ~2 vs ~1.05) as the explanation. This directly
   contradicts the independence assumption in 2611.38968.
4. A position-seeded **subtractive** variant for KV. WitCert covers zero-storage dither for INT8 KV
   certificates, so "zero-storage" alone is not novel. The 2-bit V / hybrid use is.

## Risks for novelty claims
- 2609.39185 has already claimed "deterministic zero-storage dither helps hybrid models" for the *state*.
  The paper must separate V-cache (attention) from state clearly and cite it.
- 2611.11780 and the recurrent-state papers already make the "correlated/persistent error > magnitude" argument
  in other settings. Present rho_eff as new for KV, not as a new principle.
- Coverage limits: the arXiv API matches abstracts only, so papers that mention dither only in the body
  could be missed. The 2609.39185 HTML was not read past ~100k of its 121k chars. No full PDFs were read.
