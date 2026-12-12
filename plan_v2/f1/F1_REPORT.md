# F1: serialized bytes vs declared bits of public checkpoints

Date: 2026-12-12. Run in a CPU container, reading only the headers (HTTP range requests on the safetensors header / first 16 MB of each GGUF).
Script: `f1_bytes_audit.py`. Input: `checkpoints.json`. Raw result: `f1_results.csv`.

## Method

- One base model: **Llama-3.1-8B-Instruct**, 30 public checkpoints across 13 formats (GPTQ, AWQ, compressed-tensors w4a16, AutoRound, NVFP4, MXFP4, bnb-nf4, unsloth-dynamic, HQQ, AQLM, QTIP, EXL2, GGUF).
- `serialized_linear_bpw` = total bytes of every tensor belonging to the 224 linear layers (q/k/v/o/gate/up/down, including qweight, scales, zeros, g_idx, codebooks, bias) × 8 / 6.98e9 (number of linear parameters).
- `whole_bpw` = total bytes of every tensor in the file × 8 / 8.03e9 (all parameters, including embedding + lm_head).
- Sanity check: the BF16 copy gives exactly 16.0000 bpw, and EXL2 gives 3.999/2.999/4.500 against declared values of 4.0/3.0/4.5. The counter is correct.
- 1/30 failed: GGUF `Q4_0_4_4` (type 31 is not supported by the `gguf` library version in use). It is excluded and does not affect the conclusion.

## Results (nominal "4-bit" group)

| Checkpoint | Linear bpw | Whole-model bpw |
|---|---:|---:|
| EXL2 4.0bpw | 3.999 | 4.94 |
| bnb nf4 | 4.127 | 5.68 |
| AWQ int4 g128 | 4.156 | 5.71 |
| GPTQ int4 g128 (act-order, g_idx) | 4.162–4.165 | 5.71 |
| AutoRound 4bit | 4.162 | 5.71 |
| MXFP4 (2 releases) | 4.250–4.251 | 5.79 |
| GGUF IQ4_XS | 4.274 | 4.42 |
| AutoAWQ g64 | 4.313 | 7.94 (non-linear tensors kept at high precision) |
| unsloth dynamic bnb-4bit | 4.427 (some linears kept in bf16) | 5.94 |
| NVFP4 (3 releases), HQQ g64 | 4.500 | 6.00 |
| GGUF Q4_K_S | 4.536 | 4.67 |
| GGUF Q4_K_M | 4.798 | 4.89 |

Nominal "2-bit" group: QTIP 2.006, AQLM 2x8 2.005, AQLM 1x16 **2.272** (codebook 0.27 bpw), AutoRound 2bit **2.568**, GGUF IQ2_M **2.697**, Q2_K **2.942**. Nominal 3-bit: EXL2 2.999 vs GGUF Q3_K_M **3.844**.

## Applying the preregistered gate (from the docstring, written BEFORE the run)

- (a) declared vs serialized ≥ 0.02 bpw for some family: **PASS**. Linear-only: from +0.16 (GPTQ/AWQ) up to +0.94 (Q2_K). Whole-model: +0.4 to +2.0, because embedding/lm_head stay in 16-bit in the HF formats.
- (b) two methods at the same nominal bit width differing by ≥ 0.10 serialized bpw: **PASS**. The 4-bit group spans 3.999 → 4.798 (linear) and 4.42 → 6.00 (whole-model). The 2-bit group spans 2.005 → 2.942.

**Gate conclusion: PASS → F2 is warranted** (a GPU job to check whether the quality ranking *flips* when plotted on serialized bpw instead of nominal bits).

## Honest caveat (why this is not yet a paper)

- Part of this gap is already known in the community: EXL2 and llama.cpp report true bpw, and the QuIP#/AQLM/QTIP papers count codebooks into their bits. A table of overheads alone is **not new**.
- The only contribution that would be new enough: **a ranking flip on a common Pareto chart** (same eval, same tokenizer, same context) between the nominal axis and the serialized-bytes axis, plus a reproducible byte-counting standard. Without at least one flip at matched bytes, F2 shrinks to a protocol section (as decided in W0-02).
- Two axes are needed because they answer different questions: linear-bpw (comparing quantization algorithms) and whole-model (RAM/disk at deployment). GGUF is the clearest case: it pays more on linear (Q4_K_M 4.80) but less on whole-model (4.89 vs 5.71 for GPTQ), because GGUF also quantizes the embedding/lm_head.

## Implication for Plan V2

F2 (see `../PLAN_V2.md`): measure PPL (WikiText-2 + C4-val, ctx 2048, same splits as `plan_v1/w1/W1-01`) for ~16 representative checkpoints, then plot two Pareto fronts (nominal vs serialized). Preregistered: *flip* = pair (A,B) with A better than B at the same nominal bits, but B ≥ A on the Pareto front by serialized bytes (B lies above A's interpolated front by ≥ 1% PPL).
