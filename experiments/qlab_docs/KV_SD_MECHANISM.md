# Why sigma-delta KV quantization explodes on keys (and not on values)

Observed (Kaggle T4, exact causal emulation, FP residual block B=128, WikiText-2, 146 × 2048 windows):

| model | K method | 2 bit | 3 bit | 4 bit | per-token K (2/3/4 bit) |
|---|---|---|---|---|---|
| Qwen3-1.7B-Base | sd (plain error feedback) | 10540 | — | 2046 | 16.42 / — / 9.97 |
| Qwen3-1.7B-Base | sdc (feedback clipped to ½ step of the current token) | 14188 | 6407 | 1471 | |
| SmolLM2-1.7B | sd | 41501 | 11.36 | — | 147.7 / 8.56 / — |

On values the same quantizers are benign (Qwen3 V: sd 9.57, sdc 9.56 vs per-token 9.52 at 2 bit; FP 9.39).

## Hypotheses tested

1. **Sink-token error propagation** (absolute error of a huge-norm token fed into a small-norm one).
   Synthetic probe (`qlab/probes/sd_probe.py`) shows the effect (relative error 15× on the token after a sink).
   **Rejected as the main cause**: the clipped variant `sdc` removes it (relative error ≤ 3× per-token) but still explodes.
2. **Loss of the exact zero level.** **Rejected** (`sd_mech.py`): neither quantizer leaves any channel error exactly zero on real keys.
3. **Attention hijack by heavy-tailed score errors.** **Confirmed** (`sd_mech2.py`, Qwen3-0.6B-Base, real post-RoPE q/k/v, query block 384–511 attending to quantized blocks 0–383):

| layer | bits | max positive score error tok / sdc | attention-output rel. error tok / sdc | attention mass on quantized keys FP / tok / sdc |
|---|---|---|---|---|
| 0 | 2 | 20.1 / 265.0 | 0.13 / 1.36 | 0.21 / 0.03 / **1.00** |
| 0 | 4 | 17.4 / 76.9 | 0.13 / 1.19 | 0.21 / 0.04 / **0.93** |
| 7 | 2 | 14.6 / 57.3 | 0.47 / 2.63 | 0.60 / 0.43 / **1.00** |
| 14 | 4 | 3.9 / 8.7 | 0.12 / 0.19 | 0.58 / 0.58 / 0.60 |
| 27 | 2 | 11.9 / 29.0 | 0.49 / 2.71 | 0.79 / 0.71 / **0.99** |

The *standard deviation* of the score error grows only 1.5–3× under error feedback (`sd_mech.py`), but its **positive tail**
grows 4–13×: a few quantized keys receive scores tens of nats too high and capture essentially all softmax mass, so the
attention output is replaced by (wrong) cached values. Per-token rounding errors are bounded per key *in the key's own
direction*; error feedback transports a neighbour's residual — computed against a different key — into a key whose
dot product with the query can then be large and coherent. Keys have strong outlier channels (max/median per-channel
|k| = 26–284), so a half-step of the current token is still large in absolute terms. Values enter linearly (no
softmax), so the same noise only averages out.

**Take-away for the paper:** noise shaping along the token axis is incompatible with softmax-addressed memory unless the
*score* error is controlled (e.g. feedback in the query-weighted metric, or bounding q·e); MSE/variance-based analyses
of KV quantization miss this failure mode — the right metric is the tail of the score error / attention mass shift.
