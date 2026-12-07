# Proposed methods — Round 4

## M-R4-01 — Packed-Kernel Robust PTQ (PKR-PTQ)

**Question:** Can PTQ optimize the real packed execution path rather than a fake-quant proxy, and remain stable across supported shape/kernel regimes?

**Objective:**

`J(\theta)=\mathbb{E}_{x\sim D,\,h\sim\mathcal H}[\ell(f^{\mathrm{pack}}_{\theta,h}(x),y)] + \lambda\,\mathrm{CVaR}_{\alpha}(\Delta\ell_h) + \mu\,\mathrm{Latency}_{p95}(h),\quad \mathrm{bytes}(\theta)\le B.`

**Algorithmic sketch:** Enumerate a small candidate set of legal scales/rounding/group layouts; execute candidates through the exact packed backend on a stratified set of shapes; fit a cheap surrogate only after collecting packed-path residuals; choose a Pareto-feasible candidate using worst-shape risk, not fake-quant loss. Inference has no extra adaptation beyond the selected packed weights.

**Closest baselines:** BF16; RTN; GPTQ; AWQ; SINQ; KernelQuant; current native backend; deterministic LayerCast/TBIK-style reduction as diagnostic; actual packed kernels.

**Novelty boundary:** Potentially new only if low-bit packed-weight method ranking and robust objective yield a reproducible improvement beyond hardware-aware PTQ and deterministic inference. HEAL/LayerCast already cover kernel-boundary numerical reliability at other precision regimes.

**Risks:** Kernel access and supported formats; high variance across device/shape; could collapse into a systems benchmark rather than a new PTQ method.

**Kill/advance gate:** Require rank reversal or meaningful cross-shape robustness gap on ≥2 model families; ≥0.5 pp task or ≥0.001 NLL improvement at matched bytes, with no unacceptable p95 regression. Otherwise kill method claim and retain evaluation finding only.

## M-R4-02 — RoPE-Phase-Calibrated Q/K Projection PTQ (RPC-Q)

**Question:** Can weight-only Q/K projection quantization preserve relative-position attention behavior under long-context RoPE regimes without quantizing the KV cache?

**Objective:**

`D_{\mathrm{RoPE}}(\theta)=\mathbb{E}_{x,p,q,h}\left[w(p,q,h)\,\rho\left(a^{\theta}_{h,p,q}-a^{\mathrm{BF16}}_{h,p,q};m_{h,p,q}\right)\right],\quad a_{h,p,q}=q_{h,p}^{\top}k_{h,q}.`

**Algorithmic sketch:** Collect Q/K projection traces across position and RoPE-frequency strata; weight calibration samples by relative-position and attention-margin risk; select legal Wq/Wk scales/rounding jointly while keeping KV cache and attention accumulation BF16 in the first isolation study. The selected weights are static, so no position-dependent inference path is added.

**Closest baselines:** GPTQ; AWQ; RTN; QuaRot; SpinQuant; KernelQuant; uniform long-context calibration; BF16 Q/K and BF16 KV cache.

**Novelty boundary:** Distinct from PM-KVQ/MixKVQ which quantize KV cache, and from KernelQuant which preserves representation kernels. Must show Q/K weight projection phase/relative-distance effects after controlling activation magnitude and cache precision.

**Risks:** Long-context datasets and exact RoPE scaling; confounding with KV cache, attention kernel and positional interpolation; likely architecture-specific.

**Kill/advance gate:** Require a position/frequency interaction with CI excluding zero on ≥2 models; ≥0.5 pp long-range retrieval or ≥0.001 NLL improvement at matched bytes; no effect if only cache quantization explains it.

## M-R4-03 — Causal-Circuit-Constrained Safety PTQ (CCS-PTQ)

**Question:** Can a causal refusal circuit be protected under low-bit PTQ more efficiently than generic layer sensitivity while preserving benign utility?

**Objective:**

`\min_{b\in\mathcal B}\;\mathbb{E}[L_{\mathrm{utility}}(b)] + \lambda\,\mathrm{FNR}_{\mathrm{unsafe}}(b) + \gamma\,\mathrm{FPR}_{\mathrm{benign}}(b)\quad\text{s.t.}\quad \mathrm{bytes}(b)\le B,\;\mathrm{Mediation}(b)\ge \tau.`

**Algorithmic sketch:** Identify the detection/safety-neuron/refusal-head pathway using paired harmful/benign prompts; estimate causal contribution with activation patching and targeted-vs-random ablations; impose a minimum pathway mediation constraint during bit allocation; evaluate false-negative and over-refusal separately. No new circuit discovery claim.

**Closest baselines:** BF16; AWQ; GPTQ; QUIK; AQLM; QUIP#; uniform mixed precision; generic activation sensitivity; CBSE after quantization; random protected components.

**Novelty boundary:** Safety degradation under quantization and the detection-to-refusal circuit/CBSE are already published. Novelty must be a causal quantization-aware allocation method with equal-byte and random-component controls.

**Risks:** Safety evaluation requires human validation; judge bias; model access and attack suite licensing; circuit portability uncertain.

**Kill/advance gate:** Require ≥3 pp unsafe FNR reduction at equal bytes with over-refusal increase ≤1 pp and utility drop ≤0.5 pp across ≥2 models; otherwise no-go.

## M-R4-04 — End-to-End RAG Quantization Budgeting (RAG-QB)

**Question:** Can one jointly allocate precision across embedder, vector index, reranker and generator to maximize grounded multi-hop answer quality under storage/latency constraints?

**Objective:**

`\max_{b_E,b_I,b_R,b_G}\;\mathbb{E}[U_{\mathrm{grounded\ answer}}]-\lambda L_{p95}-\mu E_{\mathrm{joules}}\quad\text{s.t.}\quad M(b_E,b_I,b_R,b_G)\le B.`

**Algorithmic sketch:** Build a stage-wise counterfactual profile on a fixed multi-hop RAG benchmark; estimate stage and cross-stage marginal gains; allocate bytes with a small discrete search over legal formats; validate with full pipeline including indexing, retrieval, reranking, grading, and generation.

**Closest baselines:** FP16 all; quantize one stage at a time; independently optimized stages; existing vector-store PQ/OPQ; generator GPTQ/AWQ; MLPerf E2E RAG reference.

**Novelty boundary:** E2E RAG benchmark and vector-store quantization already exist. Novelty must be the joint quantization budget allocator and measured non-additive cross-stage interactions.

**Risks:** Broader scope, multiple model dependencies, corpus and index rebuild cost; could become a systems paper.

**Kill/advance gate:** Require joint allocation to improve grounded answer utility or Pareto hypervolume over independent allocation at same actual bytes and p95 latency on multi-hop queries; otherwise reserve as application study.