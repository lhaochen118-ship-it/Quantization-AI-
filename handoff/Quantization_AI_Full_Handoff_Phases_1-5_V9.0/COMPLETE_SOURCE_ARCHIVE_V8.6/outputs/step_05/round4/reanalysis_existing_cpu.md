# Reanalysis of V8.3 CPU data — Round 4

**Type:** offline descriptive reanalysis only; no model training or inference was run.

Files used: `round3/upgrade_edges.csv`, `round3/interaction_squares.csv`.

Key descriptive observations:

- Across 1,152 edges per toy architecture, dev-harm rate at threshold `dev_gain < -1e-4` is 31.9% for plain MLP and 41.1% for residual MLP.
- This aggregate hides strong upgrade dependence: plain `(8,32)` has 48.6% dev-harm; residual `(4,16)` has 49.0%.
- Layer dependence is large in these six-block toy networks: residual layer 0 has 100% dev-harm edges; plain layer 3 has 66.7%; plain layer 5 has 8.3%.
- Plain MLP squares show 33.6–39.2% positive complementarity and 44.9–54.6% substitution by upgrade type; residual MLP squares show much lower rates under the same `1e-4` descriptive threshold.

**Interpretation:** these patterns motivate architecture-conditioned quantization studies and cautions against transferring toy MLP interaction rates to Transformers. They do not establish a causal effect of residual connections: there are only six related trained networks, edges/squares share plans, and the dataset/model family is a small digits benchmark. No p-values or independent-sample inference are appropriate.
