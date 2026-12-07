# Failed / inconclusive / blocked experiments
| ID | Status | Explanation |
|---|---|---|
| E04-P1-cheap/pilot/expansion | BLOCKED / NOT RUN | No CUDA, checkpoints, actual teacher rollout, two-suite sign validation or faithful baseline. CPU result is mixed; no promotion. |
| E04-P2-cheap/pilot/expansion | BLOCKED / NOT RUN | No LLM or GPTQ/BALANCER; custom payload comparison under cap, no exact matches. Learned rule not fitted; no promotion. |
| E04-P3-cheap/pilot/expansion | BLOCKED / NOT RUN | No LLM or official same-query comparators. CPU proxy improves fit without improving allocation; no promotion. |
| D05-SEA | EXECUTED; MIXED | Seed 23 worse than flip/KL; seed 37 signed/unsigned identical. Not evidence to discard LLM hypothesis. |
| D05-PGRE | EXECUTED; INCONCLUSIVE | 18 comparisons correlated, byte mismatch and restricted grid; regret reduction ~2.38%. |
| D05-CNRG | EXECUTED; NEGATIVE FOR PROXY | Better RMSE does not lower selection regret. This is a limited one-anchor random-pair diagnostic, not a faithful CNRG implementation. |
| INF05-01 | FAILED_INFRA | Runtime streaming attempt unsupported, then synchronous CPU execution succeeded. |
| INF05-02 | BLOCKED_INFRA | Hugging Face and GitHub runtime DNS failures, no clones or downloads. |

No expensive jobs, no cherry-picked reruns. Same exact CPU script rerun once; results identical. Strong baselines absent, no statistical claims of novelty or SOTA. Original 12/36/72h tier gates remain unopened.
