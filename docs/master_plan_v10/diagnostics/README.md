# CPU diagnostics for Master Plan V10.0 (Appendix E)

All scripts ran on CPU with Qwen3-0.6B-Base. `kfac_sep.py` and `kfac_tok.py` use WikiText-2 train for gradients; `ktail.py` and `vns.py` evaluate on WikiText-2 test (3 × 2048 tokens).
Each one writes its result as JSON next to itself. The logs are the raw stdout.

| Script | Diagnostic | Output | Appendix |
|---|---|---|---|
| `kfac_sep.py` | D-KFAC: log-additive separability of row×column sensitivity; check of the K-FAC plug-in | `kfac_sep_Qwen3-0.6B-Base.json`, `kfac_q06b.log` | E.1 |
| `kfac_tok.py` | D-KTOK: how much of the k/v gradient energy sits on each token (attention sink) | (log in the transcript) | E.2 |
| `ktail.py` | D-KTAIL: K-cache quantizers (tok/chan/chanclip/chanqm) — tail of the score error, TV, ΔNLL | `ktail_Qwen3-0.6B-Base.json`, `ktail_q06b.log` | E.3 |
| `vns.py` | D-VNS: test of V10-PROPOSAL's value-cache noise shaping (TV-NS) on a real LLM | `vns_B32.json`, `vns_B32.log` | E.4 |

Evidence level: [PRE] (one model, 3 sequences). These results are not a GPU gate result.
