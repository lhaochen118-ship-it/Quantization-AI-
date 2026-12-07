# Research trends — evidence, boundaries and provisional gaps

## Taxonomy
| Nhóm | Đối tượng / cơ chế | Bằng chứng đại diện | Trục đánh giá |
|---|---|---|---|
| Weight PTQ | Rounding, Hessian, codebook | P023–P024, P029–P030, P036, P052 | effective bits, NLL, compute calibration |
| Activation | outlier redistribution, transform, mixed bit | P001–P003, P007, P025, P027–P028, P062 | activation memory, kernel cost, quality |
| Reconstruction | local, block, attention-aware, correction | P010, P013, P037–P039, P064 | local error vs end-to-end |
| Error geometry | concentration, alignment, task curvature | P002, P029, P041, P046 | matched direction / norm, held-out |
| KV cache | K/V asymmetry, residual, group granularity | P022, P031–P032 | prefill/decode, context, effective bytes |
| Recurrent state | persistent writes, temporal error | P015, P017–P021, P050–P051 | horizon, write frequency, memory |
| QAT | low-rank, trainable scales, on-policy | P004, P014, P033–P034, P040, P054, P063–P065 | training cost, same data/compute |
| Reasoning/behavior | token weighting, decision trajectory | P014, P040, P046–P049 | task success, output length, reliability |
| Hardware / FP4 | legal code/scale, format, scheduling | P042–P045 | actual memory, latency, throughput |
| Diffusion & vision | denoising error, timestep, scale | P006, P011–P012, P049, P059–P061 | FID/PSNR/task; trajectory |
| MoE / multimodal | expert and modality allocation | P090, P096, P104, P125 (index only) | routing, imbalance, calibration shift |
| Automated design | closed-loop design search | P016 | search cost, reproducible policy |

## Timeline / direction of change
2019–2022: equalization, learned quantizer, Hessian/rounding and robust QAT form the methodological foundation (P052–P058, P061, P064–P065). 2023–2024: practical LLM weight and activation quantization, rotations, KV caches, parameter-efficient training (P023–P036). 2025–2026: attention-aware dependency correction, structured transforms, alignment and error propagation (P001–P012, P037–P041). Sep–Dec 2026: recurrent update-specific work (P015, P017, P019–P021), robust refinement and reasoning recovery (P013–P014), actual deployment tradeoffs (P042–P045). These are qualitative trends in this screened set, not bibliometric growth rates or proof of complete temporal coverage.

## Threat map (not Step 3 novelty certification)
| V3 candidate | Closest work | What is already occupied | Provisional unresolved question |
|---|---|---|---|
| A1/A01–02 | P002/P041/P046/P029/P052 | Directional sensitivity, alignment, task-aware rounding, matched-error behavior | Can low-cost predictors transfer across LLM domains and actual discrete perturbations? |
| A2/A04 | P010/P037–040/P041/P044 | Cross-layer/attention dependence, error correction and interference | Can a predictor generalize to non-adjacent layer pairs on unseen tasks at matched budget? |
| A3 | P013/P061/P047 | Robust refinement, calibration flatness and token weighting | Are gains due to distribution-dependent geometry rather than more calibration? |
| A4/A5/A06 | P001/P007/P008/P027/P028/P042–045 | FPT, low-rank compensation, formats and allocation | Is the marginal benefit above strong combined baselines large enough? |
| B1/B2/B5 | P015/P019–021 | Coherent recurrent errors, update direction, writeback/horizon dependence | When do mechanisms fail across architectures/inputs? |
| B3/B4/B03 | P017/P020/P021/P022 | Joint KV/state allocation, residual/feedback, temporal precision | Does a material interaction remain after accounting for metric nonlinearity and memory? |
| C1/C3/C5 | P013/P014/P040/P047/P048 | Proxy/task gap, token-weighted calibration, on-policy recovery | Can compute-matched PTQ recover held-out decision reliability without training? |
| C2/C4/C06 | P014/P046/P047/P049 | Trajectory divergence, behavioral error structure, instability-weighted calibration | Is downstream intervention consequence predictive beyond margin, entropy and on-policy proxies? |
| D | P042–P045/P016 | Code-scale legality, format interactions, automated search | Can a hardware constraint explain a distinct scientific mechanism? |

## Reading priority, not final topic selection
A and C: high-priority comparative reading. A is feasible for cheap frozen-model pilots but novelty risk high. C has strong applied motivation but on-policy and critical-token overlap high; stochastic rollout cost and evaluator bias must be addressed. B: selective priority, immediate overlap with several 2026 preprints and greater runtime instrumentation burden. D: cross-cutting constraint, not a fourth main project yet. MoE, diffusion, VLM, world models: secondary only; world-model-specific evidence insufficient, no unsupported novelty claims. P067–P127 include unresolved leads (no primary individual metadata) and must not be treated as evidence of gaps or confirmed findings.

## Guardrails for later review
No claim from abstract alone becomes a theorem, verified speedup or project reproduction. A difference between metrics is not a causal mechanism; an interaction on nonlinear accuracy is not necessarily physical coupling. Need fixed-input teacher forcing vs free running, equal tokens / calibration compute / memory including metadata, family and domain held-out, and strong nearest method. All open questions here are provisional; detailed gap certification is explicitly Step 3, not performed now.
