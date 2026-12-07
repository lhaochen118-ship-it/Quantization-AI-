# FCA-PTQ — Fault-Channel-Aware Code Assignment

**Problem:** Conventional low-bit quantizers optimize numeric distortion but assume the stored bit pattern is read without corruption. Packed codewords have a nonuniform error channel: a bit flip may cause a small or catastrophic numeric jump depending on the code assignment and physical bit.

**Core:** Optimize the permutation π mapping quantization levels q_i to b-bit codewords under measured bit-flip probabilities p_k and occupancy P(i): D_fault(π)=Σ_i P(i)Σ_k p_k[c_{π⁻¹(π(i)⊕2^k)}−c_i]^2. Add a hardware decode-cost penalty and constrain actual storage to remain unchanged.

**Algorithm:** 1) Profile code occupancy and per-bit fault channel for each packed format. 2) Solve a small codeword assignment problem with simulated annealing or integer optimization. 3) Co-optimize optional scale protection. 4) Implement lookup/fused decode and compare with natural binary and Gray coding.

**Novelty boundary:** Do not claim first bit-flip analysis or first robust LLM inference: RoR, LLMFI, SAVE, BFAVerifier and gguf-faultscope are closest. The candidate novelty is channel-aware permutation of scalar quantization codewords under a deployable decode constraint.

**Risk:** High: code mapping may add decode overhead, and actual hardware fault channels may be too rare or format-specific.

**Gate:** CPU toy proof-of-concept passes; real packed format parser and measured channel; then one hardware backend.

# VocabReach-PTQ — Reachability-Constrained Output-Head Quantization

**Problem:** Average output reconstruction can hide loss of token support. Recent work measures tokens that become globally non-argmaxable after output-head quantization, but does not itself provide a budgeted quantizer that preserves selected token support.

**Core:** For token t define γ_t(W)=max_{||h||₂≤1}[w_tᵀh−max_{j≠t}w_jᵀh]. Preserve γ_t≥m_t for a selected critical set T while minimizing quantization distortion and respecting actual byte budget. Use certified witness directions or convex-hull margin surrogates.

**Algorithm:** 1) Identify critical token families and witness directions. 2) Quantize all rows with baseline PTQ. 3) Selectively protect or correct rows whose reachability margin falls below threshold. 4) Re-evaluate surface-form and protocol reachability.

**Novelty boundary:** Silenced-token counting and convex-hull geometry are already published/preprinted. Novelty must be the constrained PTQ objective, byte-matched improvement, and operational surface/protocol evaluation—not the phenomenon itself.

**Risk:** High overlap with arXiv:2611.29536 and T05 in the old registry; requires full paper/code audit before any novelty claim.

**Gate:** Reproduce the published diagnostic; show a held-out margin predictor and a byte-matched method gain.

# GSA-PTQ — Grammar-State-Aware Quantization

**Problem:** Guided decoding masks illegal tokens, so global NLL can be a poor proxy for the conditional distribution that actually chooses among legal tokens. A quantized model may remain syntactically valid but choose semantically wrong values.

**Core:** Let A(s) be the legal token set at grammar state s. Optimize L_GSA=E_s[KL(softmax(z_FP|A(s)) || softmax(z_Q|A(s)))] + λL_semantic while constraining actual bytes and inference overhead.

**Algorithm:** 1) Trace parser states and legal sets on calibration schemas. 2) Compute conditional logits and state coverage. 3) Select calibration states and layer/row precision using legal-set regret. 4) Validate on disjoint grammar families with semantic validators.

**Novelty boundary:** I04-15 studied semantic action equivalence for tool actions; this candidate concerns grammar-conditioned legal-token distributions and structured output semantics. No direct quantization-specific grammar-state allocator surfaced in the bounded search.

**Risk:** Moderate: may be a narrow application; need show transfer across JSON, regex, EBNF and model families.

**Gate:** Show global NLL fails to predict legal-set errors and conditional objective improves semantic success at equal bytes.

# LEP-PTQ — Late Evidence Pathway Preservation

**Problem:** Context evidence can be represented in intermediate layers but suppressed before generation. Generic layer sensitivity may not protect this arbitration pathway.

**Core:** For paired context answer y_c and parametric prior answer y_p, track Δ_l=z_l(y_c)−z_l(y_p). Preserve selected late-layer contrastive margins while minimizing PTQ error and holding bytes fixed.

**Algorithm:** 1) Build conflict prompts with factual/counterfactual controls. 2) Trace layerwise margins and reversal onset. 3) Identify causally relevant late layers. 4) Add a contrastive margin term or selective precision to those components. 5) Test held-out conflict types and general knowledge.

**Novelty boundary:** Grounding audits and context-conflict datasets already exist. The novelty target is the interaction between PTQ and the late-layer reversal mechanism, followed by a byte-matched quantizer that preserves it.

**Risk:** High: recent arXiv work already identifies late-layer reversal; need verify full paper and establish PTQ-specific causal effect.

**Gate:** Replicate late-layer reversal; show PTQ shifts it; show selective protection helps beyond generic sensitivity.

# CEF-PTQ — Causal Explanation Fidelity PTQ

**Problem:** Existing quantization studies of self-explanations assess NLE quality and faithfulness, but surface plausibility can conceal whether explanations track the model's actual causal dependencies.

**Core:** Use paired interventions I on causal features and require explanation claims to change only when the corresponding causal feature changes. Optimize L_CEF=L_task+λL_intervention-consistency+μL_unsupported-claim under a byte budget.

**Algorithm:** 1) Create synthetic tasks with known causal variables. 2) Generate paired inputs differing in one cause. 3) Label required claim changes/invariances. 4) Estimate quantization-induced explanation drift. 5) Protect components only if causal fidelity improves without answer regressions.

**Novelty boundary:** Self-explanation quality/faithfulness under quantization is already studied in Findings EMNLP 2026. The proposed extension is intervention-based causal fidelity and a quantization objective, not generic NLE scoring.

**Risk:** High: explanation faithfulness is difficult to operationalize and judge reliability may dominate.

**Gate:** Validate metrics on synthetic ground truth and human adjudication before training/quantization experiments.