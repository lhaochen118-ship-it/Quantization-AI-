# V8 — Step 05 partial execution (2026-12-05)
Steps 1–4 CONDITIONAL, Step 5 BLOCKED (CPU diagnostics performed), Steps 6–12 NOT_STARTED. `current_step=5`, `last_executed_step=5`, `next_step=5` (resume blocked work, authorized). `completed_steps` remains empty. Main/backup null. GPU 0h; 900h/week reported, not verified.
Actual CPU: 234 metrics, 768 PGRE configs, 120 CNRG triples (overlap with PGRE), 48 SEA configs; same-runtime rerun seven CSV identical. No official LLM baseline run, no final test, no confirmed scientific novelty. SEA mixed, PGRE cap-only inconclusive, CNRG proxy-fit improvement without selection benefit. See outputs/step_05/05_Exploratory_Experiments.md and limitations.md. Resume Step5 only after remote admission, no Step6.

## V8.1 addendum
80 hypotheses, 8 groups, 12 suites, 15 ranked directions and 15 priority tests stored in expansion. Design only. No new experiments or GPU, no promotion, Step 5 BLOCKED unchanged. Original V8 evidence preserved.

## V8.2
48 design-only tests, 12 P0; raw CPU reanalysis only. Cal oracle transfer bottleneck in measured toy pools; no exact-byte PGRE intersection. No new model/GPU runs, no gate change.

## V8.3
42 design-only tests (9 P0), 6 suites; 170 cumulative Step5 entries. 17 topic-level source records. Reanalysis 768 CPU plans only, 5 CSV rerun hashes identical. Nonmonotonicity and interaction do not imply greedy failure: 36/36 replay cal oracle parity. Local dominance 13/18 with actual unequal bytes. No new model or GPU, final test untouched, no promotion or scope change. Step5 BLOCKED.
