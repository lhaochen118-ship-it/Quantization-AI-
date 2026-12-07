# Rejection and merge log
Không tính các hướng sau vào 34 hypotheses được giữ. Một số diagnostics trong 34 là thành phần kiểm chứng proposal, không phải 34 paper ideas độc lập. 

| ID | Rejected / merged idea | Reason / evidence | Disposition |
|---|---|---|---|
| X04-01 | Generic function-space Fisher loss | P041/P002 đã bao phủ; chỉ giữ validity/regret test | reject standalone |
| X04-02 | All-pair Shapley graph with quadratic allocation | N401 CoopQ v2 đã trực tiếp làm | reject; M04-01 conditional residual only |
| X04-03 | Adjacent interaction mixed precision | CASA / TWLA ILA-AMP | reject |
| X04-04 | Global mean-field plan sensitivity | MixQuant v2 §4.1–4.2 | reject |
| X04-05 | Penalize low-bit assignments | MixQuant v2 §4.3 | reject |
| X04-06 | Rank + bits global gain curves | BALANCER | reject; M04-02 crossover only |
| X04-07 | Generic rotation + low-rank repair | FPTQuant/WUSH/P008/BALANCER | reject combination |
| X04-08 | Worst-direction robust reconstruction | DRQ | reject |
| X04-09 | Token entropy/margin weighting | RSQ/DPQ/OnPTQ | reject |
| X04-10 | Counterfactual greedy rollout risk | OnPTQ | reject |
| X04-11 | Student-generated QAT trajectories | Right On Q | reject |
| X04-12 | Semantic reward as such | CSR | reject; M04-03 legal PTQ and signed utility only |
| X04-13 | Generic target-aware calibration | DPQ/FragCal-DC | reject |
| X04-14 | State precision proportional to lifetime | STEPQuant | reject |
| X04-15 | Small-update residual bypass/direction | LRB/BDR | reject |
| X04-16 | Joint KV/state general allocation | P017 | reject |
| X04-17 | Generic stochastic rounding | P015/P021 | reject |
| X04-18 | FP4 code/scale search | CHALICE/P043/P045 | reject |
| X04-19 | Energy optimized scheduler | No power instrumentation verified | defer D04 |
| X04-20 | MoE/diffusion/world model unified method | E01–E06 deferred; insufficient audit and scope | defer |
| X04-21 | Each budget/bit/model as new hypothesis | Same mechanism; no independent prediction | merge into controls |

Stop criteria in registry are provisional falsifiers. No rejected hypothesis was experimentally refuted here: rejection means literature overlap, poor identifiability, or feasibility.
