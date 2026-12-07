### MPQ-6 — Multiplicative Path Quantization

**Hypotheses:** AF01,AF02,AF05,AF06.

For p=SiLU(g)·u, exact Δp=ΔSiLU(g)·u+SiLU(g)·Δu+ΔSiLU(g)·Δu. Minimize block-output loss with a cheaper derivative-weighted sketch only if measured search regret beats ordinary block reconstruction at equal profiling budget. Candidate codes/scales must remain legal.

**Controls/kill:** Strongest control: full block-output reconstruction with the same candidate pool and quantizer. Synthetic pilot does not beat this control; do not claim gain.

**Budget:** 12h cap; 3/4-bit W-only, original small LLMs; conditional.

### REI-PTQ — Rule-Equivariant In-Context PTQ

**Hypotheses:** AG01,AG02,AG03,AG06.

Let σ permute label vocabulary and Tσ rename labels in demonstrations. Compare p_q(y|x,D) and σ⁻¹p_q(y|x,Tσ D), after restricting and renormalizing to valid labels. Penalize excess equivariance defect relative to dense plus ordinary task loss. Require adequate dense competence; control head reachability.

**Controls/kill:** No-demo, shuffled-demo, arbitrary labels and BF16 head restore; DPQ/GPTQ/AWQ at equal tokens.

**Budget:** 12h cap; synthetic rule episodes plus public held-out classification templates.

### JRP-PTQ — Jacobian-Response Preserving PTQ

**Hypotheses:** AJ01,AJ02,AJ06.

For benign fixed intervention v, central finite-difference R_f(x,v)=[z_f(h+εv)−z_f(h−εv)]/(2ε), using centered target-logit contrasts. Optimize clean objective + λ||R_q−R_dense||². Fit on a few directions; test held-out directions and ε.

**Controls/kill:** Scalar dose re-tuning, quantized-derived steering vectors, ordinary extra calibration at same forward cost. Steering Under Compression is close prior art.

**Budget:** 12h cap, benign style/sentiment; no safety-bypass experiments.

### TRD-Q — Tile-Constrained Rate–Distortion Quantization

**Hypotheses:** AH01,AH03,AH04,AH05.

Optimize D(θ)+λB_actual(θ)+μ latency_p95(θ) over legal codes, tile layouts and shared codebooks. B includes table, offsets and padding. Only claim real latency on measured decoder.

**Controls/kill:** EntroLLM post-hoc, QTIP, AQLM, CurveTQ, fixed-bit; equal real storage and backend.

**Budget:** Reserve; CPU encoding first, GPU amendment required.

### MCR-Q — Modal Counterfactual Response PTQ

**Hypotheses:** AI01,AI02,AI06.

Preserve change in correct-vs-distractor log odds under minimal image edit, conditioned on paired text-control edit. Match dense effect magnitude; add contrast loss to ordinary multimodal calibration.

**Controls/kill:** MBQ, VLM-PTQ, MCTQ, ImpQuant and same-cost unpaired weighting; separate projector vs LM.

**Budget:** Reserve; requires approved VLM scope.

### GCD-Q — Guidance-Contrast Distortion PTQ

**Hypotheses:** AK01,AK02,AK05,AK06.

Classifier-free guidance ε=ε_u+s(ε_c−ε_u). Joint error (1−s)e_u+s e_c; covariance may alter total distortion. Preserve prompt contrast at held-out guidance settings, only if ordinary scheduler correction fails.

**Controls/kill:** Q-Sched, Q-Drift, SVDQuant, deformable scheduler, sampling-aware PTQ; same NFE and seeds.

**Budget:** Defer; outside original LLM pilot scope.
