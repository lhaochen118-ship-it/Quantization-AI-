# 05F — Research Hypotheses Round 5

**Ngày chốt nghiên cứu:** 07/12/2026  
**Phạm vi:** Literature-informed hypothesis expansion; CPU toy diagnostic; chưa chạy LLM/GPU.

## Executive decision

- Hypotheses mới: **35** (5 miền, 7 giả thuyết/miền).
- Registry Step 5 tích lũy: **247 entries**; số entries không đồng nghĩa số phát minh độc lập.
- Proposed methods: **5**; priority tests: **12**; source audit records: **22**.
- GPU-hours mới: **0**. LLM/GPU pilots mới: **0**. Bước 6: **NOT STARTED**.
- Round 5 được hiểu là ủy quyền mở rộng hypothesis/design; không tự động cấp ngân sách GPU mới hoặc thay đổi ba pilot M04 gốc.

## 1. Research domains

| Group | Domain | Focus |
|---|---|---|
| AA | Vocabulary reachability geometry | Convex-hull margins, surface-form support, output-head PTQ |
| AB | Grammar-conditioned quantization | Legal-token distributions, parser-state calibration, semantic validity |
| AC | Fault-channel-aware quantization | Codeword mapping, metadata/payload risk, same-byte protection |
| AD | Context–prior arbitration | Late-layer reversal, evidence-vs-parametric-prior margins |
| AE | Causal self-explanation fidelity | Intervention consistency, explanation causality, separate from fluency |

## 2. Novelty exclusions and boundaries

- Excluded: speculative decoding/draft-target covariance (N01/N02), numeric carry (K08), top-p boundary and branch-fan-out (P04/P05/P07), generic tool action equivalence (I04-15/K01), model-editability/adapter merge (N03/Y01/T01/T02), safety-circuit preservation (Round4 X01-X07).
- AA is a high-overlap extension: token silencing and convex-hull diagnosis already exist; only a byte-budgeted reachability-preserving quantizer or a new operational metric could be novel.
- AB is distinct from semantic tool-action equivalence: it studies the conditional distribution over grammar-legal tokens and structured semantic correctness.
- AC is distinct from generic bit-flip injection: it targets codeword-to-level assignment under an actual packed-format decode constraint.
- AD is distinct from end-to-end RAG stage allocation: it studies the internal competition between contextual evidence and parametric prior.
- AE is distinct from self-explanation fluency/quality: it requires intervention-based causal fidelity.

## 3. CPU-only toy diagnostic: codeword mapping

We ran a small 4-bit scalar codebook diagnostic with 16 equally spaced levels in [-1,1]. For each occupancy distribution and per-bit flip channel, a simulated-annealing search permuted codeword assignments (5 seeds × 20,000 swap proposals). This is a toy objective only, not an LLM or hardware result.

| Scenario | Natural binary | Gray | Optimized mean | Reduction vs binary |
|---|---:|---:|---:|---:|
| uniform_iid | 1.511e-05 | 1.991e-05 | 1.511e-05 | 0.0% |
| center_heavy_MSB | 9.760e-05 | 4.791e-05 | 1.073e-05 | 89.0% |
| skewed_LSB | 1.707e-05 | 1.461e-05 | 1.261e-05 | 26.1% |

Interpretation: Gray coding is not universally optimal. Under a center-heavy occupancy and an MSB-dominant bit-error channel, the heuristic permutation reduced expected squared distortion by about 89% versus natural binary in this toy setup. Under a uniform iid channel, it found no gain over natural binary. The result motivates AC01 but does not establish LLM benefit; decode overhead, measured fault channels, group scales, and task-level effects remain untested.

## 4. Five proposed methods

### FCA-PTQ — Fault-Channel-Aware Code Assignment

**Problem.** Conventional low-bit quantizers optimize numeric distortion but assume the stored bit pattern is read without corruption. Packed codewords have a nonuniform error channel: a bit flip may cause a small or catastrophic numeric jump depending on the code assignment and physical bit.

**Core formulation.** Optimize the permutation π mapping quantization levels q_i to b-bit codewords under measured bit-flip probabilities p_k and occupancy P(i): D_fault(π)=Σ_i P(i)Σ_k p_k[c_{π⁻¹(π(i)⊕2^k)}−c_i]^2. Add a hardware decode-cost penalty and constrain actual storage to remain unchanged.

**Algorithm.** 1) Profile code occupancy and per-bit fault channel for each packed format. 2) Solve a small codeword assignment problem with simulated annealing or integer optimization. 3) Co-optimize optional scale protection. 4) Implement lookup/fused decode and compare with natural binary and Gray coding.

**Novelty boundary.** Do not claim first bit-flip analysis or first robust LLM inference: RoR, LLMFI, SAVE, BFAVerifier and gguf-faultscope are closest. The candidate novelty is channel-aware permutation of scalar quantization codewords under a deployable decode constraint.

**Risk.** High: code mapping may add decode overhead, and actual hardware fault channels may be too rare or format-specific.

**Gate.** CPU toy proof-of-concept passes; real packed format parser and measured channel; then one hardware backend.

### VocabReach-PTQ — Reachability-Constrained Output-Head Quantization

**Problem.** Average output reconstruction can hide loss of token support. Recent work measures tokens that become globally non-argmaxable after output-head quantization, but does not itself provide a budgeted quantizer that preserves selected token support.

**Core formulation.** For token t define γ_t(W)=max_{||h||₂≤1}[w_tᵀh−max_{j≠t}w_jᵀh]. Preserve γ_t≥m_t for a selected critical set T while minimizing quantization distortion and respecting actual byte budget. Use certified witness directions or convex-hull margin surrogates.

**Algorithm.** 1) Identify critical token families and witness directions. 2) Quantize all rows with baseline PTQ. 3) Selectively protect or correct rows whose reachability margin falls below threshold. 4) Re-evaluate surface-form and protocol reachability.

**Novelty boundary.** Silenced-token counting and convex-hull geometry are already published/preprinted. Novelty must be the constrained PTQ objective, byte-matched improvement, and operational surface/protocol evaluation—not the phenomenon itself.

**Risk.** High overlap with arXiv:2611.29536 and T05 in the old registry; requires full paper/code audit before any novelty claim.

**Gate.** Reproduce the published diagnostic; show a held-out margin predictor and a byte-matched method gain.

### GSA-PTQ — Grammar-State-Aware Quantization

**Problem.** Guided decoding masks illegal tokens, so global NLL can be a poor proxy for the conditional distribution that actually chooses among legal tokens. A quantized model may remain syntactically valid but choose semantically wrong values.

**Core formulation.** Let A(s) be the legal token set at grammar state s. Optimize L_GSA=E_s[KL(softmax(z_FP|A(s)) || softmax(z_Q|A(s)))] + λL_semantic while constraining actual bytes and inference overhead.

**Algorithm.** 1) Trace parser states and legal sets on calibration schemas. 2) Compute conditional logits and state coverage. 3) Select calibration states and layer/row precision using legal-set regret. 4) Validate on disjoint grammar families with semantic validators.

**Novelty boundary.** I04-15 studied semantic action equivalence for tool actions; this candidate concerns grammar-conditioned legal-token distributions and structured output semantics. No direct quantization-specific grammar-state allocator surfaced in the bounded search.

**Risk.** Moderate: may be a narrow application; need show transfer across JSON, regex, EBNF and model families.

**Gate.** Show global NLL fails to predict legal-set errors and conditional objective improves semantic success at equal bytes.

### LEP-PTQ — Late Evidence Pathway Preservation

**Problem.** Context evidence can be represented in intermediate layers but suppressed before generation. Generic layer sensitivity may not protect this arbitration pathway.

**Core formulation.** For paired context answer y_c and parametric prior answer y_p, track Δ_l=z_l(y_c)−z_l(y_p). Preserve selected late-layer contrastive margins while minimizing PTQ error and holding bytes fixed.

**Algorithm.** 1) Build conflict prompts with factual/counterfactual controls. 2) Trace layerwise margins and reversal onset. 3) Identify causally relevant late layers. 4) Add a contrastive margin term or selective precision to those components. 5) Test held-out conflict types and general knowledge.

**Novelty boundary.** Grounding audits and context-conflict datasets already exist. The novelty target is the interaction between PTQ and the late-layer reversal mechanism, followed by a byte-matched quantizer that preserves it.

**Risk.** High: recent arXiv work already identifies late-layer reversal; need verify full paper and establish PTQ-specific causal effect.

**Gate.** Replicate late-layer reversal; show PTQ shifts it; show selective protection helps beyond generic sensitivity.

### CEF-PTQ — Causal Explanation Fidelity PTQ

**Problem.** Existing quantization studies of self-explanations assess NLE quality and faithfulness, but surface plausibility can conceal whether explanations track the model's actual causal dependencies.

**Core formulation.** Use paired interventions I on causal features and require explanation claims to change only when the corresponding causal feature changes. Optimize L_CEF=L_task+λL_intervention-consistency+μL_unsupported-claim under a byte budget.

**Algorithm.** 1) Create synthetic tasks with known causal variables. 2) Generate paired inputs differing in one cause. 3) Label required claim changes/invariances. 4) Estimate quantization-induced explanation drift. 5) Protect components only if causal fidelity improves without answer regressions.

**Novelty boundary.** Self-explanation quality/faithfulness under quantization is already studied in Findings EMNLP 2026. The proposed extension is intervention-based causal fidelity and a quantization objective, not generic NLE scoring.

**Risk.** High: explanation faithfulness is difficult to operationalize and judge reliability may dominate.

**Gate.** Validate metrics on synthetic ground truth and human adjudication before training/quantization experiments.

## 5. All 35 hypotheses

### Group A — Vocabulary reachability geometry

#### AA01 — Reachability margin predicts the bitwidth at which a token becomes silenced (P0)

**Hypothesis.** The signed distance of an output-head row to the convex hull of all competing rows predicts its quantization-induced loss of greedy reachability earlier and more reliably than token frequency, row norm, or local reconstruction error.

**Mechanism.** Quantization moves output rows on a discrete grid. Rows near a supporting face can cross into the convex hull of competitors, eliminating every hidden-state direction that makes the token the unique argmax.

**Prediction.** The full-precision reachability margin will predict the first bitwidth at which each token loses argmaxability; the relation should survive controls for frequency, row norm, script, and tokenizer padding.

**Experiment.** Reproduce the silenced-token audit on at least three model families and three quantizers. Compute exact or certified approximate margins on a vocabulary subset, then follow token-level reachability across W8/W6/W4/W3 and group sizes.

**Controls.** Full-precision baseline; RTN, GPTQ, AWQ; random row permutation; frequency-only, norm-only and nearest-neighbour baselines; exclude padding and reserved tokens in a separate analysis.

**Metrics.** Certified silenced-token count; margin AUROC for future silencing; calibration of predicted bitwidth threshold; per-script and per-token-family rates.

**Falsifier.** Margin does not outperform frequency/norm baselines by a meaningful held-out AUROC, or effects vanish after controlling for tokenizer padding and pre-existing non-reachable rows.

**Closest work / novelty.** Pappalardo 2026, arXiv:2611.29536; Chen et al. 2026, Why Does PTQ Work?; prior registry T05. — HIGH_OVERLAP_DIAGNOSTIC_EXTENSION

#### AA02 — Quantization creates correlated face-collapse events rather than independent token failures (P1)

**Hypothesis.** Tokens that share a convex-hull face or local geometric neighbourhood will lose reachability in correlated groups as precision decreases; token failures are therefore structurally clustered rather than independent.

**Mechanism.** Shared quantization scales and rounding grids move nearby output rows in correlated directions. A single face deformation can push several boundary rows into the convex hull at once.

**Prediction.** Token silencing events will cluster by shared supporting facets and quantization groups; cluster size will predict abrupt vocabulary-support loss better than average row error.

**Experiment.** Track row geometry and quantization-group membership across bitwidths. Construct a token failure graph from shared active facets and compare observed cluster sizes with frequency-preserving and row-permutation null models.

**Controls.** Independent-noise perturbation matched to each row's marginal error; shuffled group assignments; per-row quantization; shared-scale quantization.

**Metrics.** Silencing-event correlation; cluster-size distribution; facet survival; mutual information between failure clusters and quantization groups.

**Falsifier.** Observed clusters are indistinguishable from independent or frequency-preserving null models, or shared facets do not predict simultaneous failure.

**Closest work / novelty.** Silenced Tokens 2026; Why Does PTQ Work?; prior T05 rare-token amplification. — MECHANISM_EXTENSION_NOT_FIRST_SILENCING

#### AA03 — Tied embeddings create a dual-use quantization conflict between input semantics and output reachability (P1)

**Hypothesis.** For tied embedding/LM-head matrices, quantization settings that preserve input embedding neighbourhoods can still damage output-side argmaxability, creating a measurable two-objective conflict absent in untied heads.

**Mechanism.** The same row participates in token lookup and output scoring. The input role depends on pairwise geometry among embeddings, while the output role depends on exposed convex-hull faces and logit margins.

**Prediction.** At equal bytes, embedding-cosine-preserving quantizers will not necessarily preserve reachable-token margins; a joint objective will outperform either single-role objective on the tied model.

**Experiment.** Compare tied and untied checkpoints where available; quantize the shared matrix once versus separate input/output copies; evaluate embedding retrieval, next-token prediction, and reachability.

**Controls.** Same quantizer, group size, bytes and calibration; tied versus untied; input-only and output-only objectives; row-norm and cosine-preserving baselines.

**Metrics.** Embedding-neighbour recall; output-head reachability; next-token NLL; task accuracy; actual bytes.

**Falsifier.** Input and output metrics move together under all tested settings, or joint optimization provides no Pareto improvement at matched storage.

**Closest work / novelty.** Why Does PTQ Work? output-head geometry; Silenced Tokens; prior T05. — MODERATE_HIGH

#### AA04 — Token-level silencing can overstate or understate surface-form loss because alternate segmentations remain available (P1)

**Hypothesis.** The loss of a token's global argmaxability does not map one-to-one to loss of its decoded surface form; alternative token sequences can preserve the string, while some token losses can break rare lexical/control sequences.

**Mechanism.** A tokenizer maps strings to token sequences, not individual vocabulary rows. The support of a surface string is a path through a tokenization lattice, so one silenced piece may be recoverable through alternate segmentations or may remove the only viable path.

**Prediction.** Surface-form reachability will be a better operational measure than raw silenced-token count, especially for byte fragments, non-Latin subwords, and special-token sequences.

**Experiment.** Build a tokenizer-aware finite-state lattice. For each affected token, enumerate valid alternative segmentations and test targeted continuation prompts with greedy and constrained decoding.

**Controls.** Raw token count; token frequency; byte fallback; tokenizer-only reachability; matched non-silenced tokens.

**Metrics.** Surface-form coverage; segmentation-path count; exact continuation accuracy; control-sequence completion rate.

**Falsifier.** Surface-form reachability is almost perfectly determined by token-level silencing, or affected strings are never elicitable in realistic targeted prompts.

**Closest work / novelty.** Silenced Tokens 2026 explicitly notes token silencing is not equivalent to observed corpus failure; tokenizer studies. — EXTENSION_BEYOND_TOKEN_COUNT

#### AA05 — Global argmaxability and grammar-conditioned reachability are different geometric properties (P0)

**Hypothesis.** A token that is globally silenced may still be the best legal continuation after grammar masking, while a globally reachable token may be practically suppressed by the legal-token subset; global reachability alone is insufficient for structured generation.

**Mechanism.** Constrained decoding changes the competitor set from the full vocabulary to the legal set A(s) at parser state s. The relevant margin is therefore state-conditional, not the global convex-hull margin.

**Prediction.** Global reachability counts will poorly predict legal-token selection quality across grammar states; conditional reachability margins will better predict schema completion and semantic correctness.

**Experiment.** For JSON/EBNF grammars, collect parser states and legal-token sets. Compute global and state-conditional margins before and after quantization; evaluate same prefixes with guided decoding.

**Controls.** Unconstrained generation; grammar masking with full-precision logits; random legal-set masks matched for cardinality; same parser/runtime.

**Metrics.** Legal-set argmax agreement; conditional KL; semantic field accuracy; grammar completion; dead-end rate.

**Falsifier.** Global margins predict legal-set errors as well as state-conditional margins across held-out grammars.

**Closest work / novelty.** Silenced Tokens 2026; XGrammar/guided-decoding documentation; no direct quantization-specific result found in bounded search. — PROMISING_CROSSOVER

#### AA06 — Low-frequency control tokens carry disproportionate protocol risk after output-head quantization (P1)

**Hypothesis.** The functional cost of losing output support is highly nonuniform: rare control tokens and delimiters can be more consequential than frequent lexical tokens despite contributing little to aggregate NLL.

**Mechanism.** Control tokens govern message boundaries, tool handoffs, constrained formats, and multimodal protocol transitions. Their importance is determined by state-transition function, not corpus frequency.

**Prediction.** A protocol-weighted support metric will identify quantization failures missed by frequency-weighted token loss and predict structured-conversation failure.

**Experiment.** Audit supported chat templates and public structured-output traces. Measure control-token margins, reachability, and sequence completion under quantization.

**Controls.** Frequency-weighted protection; random token protection; lexical-token-only protection; matched bytes.

**Metrics.** Protocol transition success; malformed-turn rate; control-token margin; extra bytes per recovered protocol success.

**Falsifier.** Control-token support remains stable or does not predict protocol failures after template/runtime effects are controlled.

**Closest work / novelty.** Silenced Tokens 2026 discusses special/control tokens as latent risk; grammar runtimes. — MODERATE_HIGH

#### AA07 — Reachability-constrained output-head PTQ can preserve critical vocabulary support at fixed bytes (P0)

**Hypothesis.** Adding a small set of certified reachability-margin constraints to output-head quantization can retain critical token support at nearly unchanged storage, outperforming frequency-only or row-norm protection.

**Mechanism.** The output-head objective is currently dominated by local weight/logit reconstruction. A reachability constraint protects the existence of a winning direction for selected tokens, not merely average row error.

**Prediction.** A margin-aware selective-row or low-rank correction will reduce newly silenced critical tokens and preserve surface/protocol coverage at matched actual bytes.

**Experiment.** Prototype a constrained quantizer on sampled output heads; use witness directions for critical tokens, optimize a byte-budgeted subset, then test across two architectures and multiple formats.

**Controls.** RTN/GPTQ/AWQ; frequency protection; norm protection; random protection; unconstrained selective precision; equal actual checkpoint bytes.

**Metrics.** Newly silenced critical tokens; surface-form coverage; NLL; task accuracy; actual bytes; kernel latency.

**Falsifier.** No improvement over frequency/norm selection at equal bytes, or reachability repair causes unacceptable NLL/latency regressions.

**Closest work / novelty.** Silenced Tokens 2026 is a diagnostic, not this proposed constrained quantizer; Critical Weight Protection is adjacent but targets safety/fairness weights. — HIGH_RISK_HIGH_VALUE

### Group B — Grammar-conditioned quantization

#### AB01 — Global NLL can remain stable while conditional distributions over legal tokens deteriorate (P0)

**Hypothesis.** Quantization can preserve ordinary next-token NLL yet substantially distort the normalized distribution over grammar-legal tokens at a parser state.

**Mechanism.** Most vocabulary probability mass may sit on illegal tokens that are masked at runtime. Global KL/NLL can be dominated by those logits and hide ranking changes within the legal subset.

**Prediction.** Conditional KL and legal-set regret will reveal degradation that global NLL misses, particularly when the legal set is small and contains near-ties.

**Experiment.** Capture parser states and full logits on JSON/regex/EBNF tasks; compute distributions before and after applying the same grammar mask; compare global and legal-set metrics.

**Controls.** Full-precision model; identical mask/parser; random masks of equal cardinality; legal-set size stratification; quantizer/bitwidth controls.

**Metrics.** KL(p_fp^A||p_q^A); legal top-1 agreement; semantic correctness; completion success.

**Falsifier.** Conditional metrics add no predictive value beyond global KL/NLL on held-out grammars.

**Closest work / novelty.** Guided decoding/XGrammar; generic logit fidelity; no direct quantized grammar-state study surfaced in bounded search. — PROMISING_CROSSOVER

#### AB02 — Calibration coverage over parser states matters more than raw prompt count (P0)

**Hypothesis.** For constrained generation, calibration data should cover grammar automaton states and legal-set shapes; many prompts traversing the same common states provide less value than fewer prompts covering rare states.

**Mechanism.** The effective output objective changes with the parser mask. Calibration on unconstrained text does not observe the conditional decision geometry induced by grammar states.

**Prediction.** State-coverage-aware calibration will outperform equal-size random text calibration on semantic validity and legal-token ranking at matched tokens and bytes.

**Experiment.** Build training/development grammars with disjoint schemas and state families. Compare random calibration, state-balanced, transition-balanced, and legal-set-entropy sampling.

**Controls.** Same number of calibration tokens; same prompts where possible; leave-schema-out validation; no test-state leakage.

**Metrics.** Legal-state coverage; conditional KL; schema completion; semantic field accuracy; calibration cost.

**Falsifier.** State-balanced selection does not improve held-out grammar families, or gains vanish when calibration token count is controlled.

**Closest work / novelty.** Prior calibration sample-selection work; guided-decoding engines; no direct quantization-specific grammar-state calibration found. — MODERATE_HIGH

#### AB03 — Quantization changes the probability of entering non-completable grammar states (P1)

**Hypothesis.** Even when grammar masking guarantees syntactic legality at each step, quantization can steer generation into legal prefixes with poor or zero completion prospects under the remaining schema constraints.

**Mechanism.** A locally legal token can move the parser into a state with few continuations or a semantically invalid branch. Quantization perturbs choice among legal transitions without necessarily producing invalid syntax.

**Prediction.** A parser-aware dead-end risk score will predict completion failures better than token-level KL or syntactic validity.

**Experiment.** Use grammars with explicit accepting/dead states and matched branch depths. Track the parser-state trajectory under FP and quantized logits.

**Controls.** Same grammar; random legal-token choices; full-precision guided decoding; beam and sampling; matched sequence length.

**Metrics.** Dead-end probability; completion rate; remaining accepting-path count; semantic validation.

**Falsifier.** Dead-end incidence is unchanged after quantization or is fully explained by schema length and branch count.

**Closest work / novelty.** Guided decoding docs; generic constrained decoding; no direct quantized dead-end analysis found. — MODERATE

#### AB04 — Schema branching factor creates a phase transition in semantic errors under PTQ (P1)

**Hypothesis.** At fixed output length and model quality, quantization-induced semantic error rises sharply when the legal-token branching factor or entropy crosses a task-dependent threshold.

**Mechanism.** A small logit perturbation has little effect when one legal token dominates, but can change the selected branch when several legal continuations have similar scores.

**Prediction.** A threshold in legal-set entropy or top-two margin will explain semantic errors better than raw bitwidth or sequence length.

**Experiment.** Construct schemas with controlled branching factors and field-value ambiguity; vary one factor at a time and estimate change points with bootstrap confidence intervals.

**Controls.** Matched token lengths; same values and prompt semantics; full precision; fixed parser; top-two margin controls.

**Metrics.** Semantic branch flip rate; legal-set entropy; top-two margin; schema success.

**Falsifier.** No reproducible threshold or branching factor adds no explanatory power after margin and length controls.

**Closest work / novelty.** Generic quantization margin studies; grammar-constrained decoding literature. — MODERATE_HIGH

#### AB05 — Syntactic validity can conceal semantic drift in quantized structured outputs (P0)

**Hypothesis.** A grammar-constrained quantized model can produce perfectly valid JSON or code while selecting incorrect values, entities, or relations; parser success is therefore a weak proxy for semantic preservation.

**Mechanism.** The grammar masks illegal syntax but does not preserve relative probability among legal semantic choices. Quantization can alter value selection while the parser still accepts the output.

**Prediction.** Semantic validation will show a larger quantization effect than syntax validity, especially in schemas with near-equivalent legal values.

**Experiment.** Use typed JSON schemas and executable structured tasks with hidden values; evaluate syntax, type, entity, relation, and end-task correctness separately.

**Controls.** Parser-only metric; same schema and decoding; full-precision; random legal candidate baseline; task-difficulty matching.

**Metrics.** Parse success; field-level exact match; relation consistency; task completion; semantic error severity.

**Falsifier.** Syntax validity and semantic correctness degrade proportionally or no additional semantic error is induced under quantization.

**Closest work / novelty.** I04-15 semantic action equivalence is adjacent but focuses tool actions; this tests grammar-constrained structured generation. — MODERATE_HIGH

#### AB06 — Rare grammar-state transitions are a calibration blind spot (P1)

**Hypothesis.** Rare parser states and low-frequency legal transitions are disproportionately vulnerable to PTQ, even when their token strings are common in unconstrained corpora.

**Mechanism.** The same token has different competitors in different parser states; a calibration set that sees the token in ordinary prose does not necessarily cover the legal-choice geometry at a rare state.

**Prediction.** State-conditioned transition frequency will predict legal-set ranking failures beyond token frequency and global logit margin.

**Experiment.** Build a transition-level dataset with state IDs, legal sets, and held-out rare states; fit a predictor using token frequency, state frequency, legal-set entropy, and quantization margin.

**Controls.** Token-frequency-only; state-frequency-only; random state holdout; schema-family holdout.

**Metrics.** Held-out legal-choice error; transition recall; state-level calibration error.

**Falsifier.** State frequency provides no additional predictive value over token frequency and global margin.

**Closest work / novelty.** Prior calibration selection; grammar runtime docs. — MODERATE

#### AB07 — Grammar-state-aware bit allocation improves semantic validity per stored byte (P0)

**Hypothesis.** Allocating precision to layers or output rows that control high-risk grammar-state decisions can improve structured-output correctness more efficiently than uniform or generic sensitivity-based allocation.

**Mechanism.** The value of a parameter depends on the parser-state legal set and semantic consequences of the next transition, not solely on average activation magnitude.

**Prediction.** A grammar-conditioned sensitivity score will yield a better semantic-validity/byte Pareto frontier than uniform, frequency-only, or generic Hessian/activation sensitivity.

**Experiment.** Estimate legal-state decision gradients on calibration grammars, allocate a small precision budget, and validate on held-out schema families and real packed inference.

**Controls.** Uniform, GPTQ/AWQ, activation sensitivity, legal-set entropy only, random precision allocation; equal actual bytes.

**Metrics.** Semantic task success per byte; field-level exact match; p95 latency; actual checkpoint bytes.

**Falsifier.** No Pareto gain at equal bytes, or the learned allocation fails on held-out grammar families.

**Closest work / novelty.** Generic mixed-precision PTQ and I04-15 semantic action equivalence; no grammar-state-specific allocator identified. — HIGH_POTENTIAL

### Group C — Fault-channel-aware quantization

#### AC01 — A channel-aware permutation of quantization codewords can reduce expected damage from memory bit flips (P0)

**Hypothesis.** The mapping from quantization levels to packed bit patterns is an optimization variable: under nonuniform bit-error probabilities and nonuniform weight occupancy, a channel-aware codeword assignment can reduce expected weight perturbation without changing the numerical quantization levels.

**Mechanism.** A bit flip maps a stored codeword to another valid codeword. Permuting which numeric level each bit pattern represents changes the expected numeric jump under the hardware error channel.

**Prediction.** The optimal mapping depends on both codeword occupancy and per-bit error rates; Gray code is not universally optimal, and a learned permutation can outperform natural binary on realistic asymmetric channels.

**Experiment.** Optimize a codeword permutation for 3–4 bit scalar quantizers using measured per-bit fault probabilities. Evaluate expected weight distortion, then inject faults into actual packed checkpoints and measure model-level task degradation.

**Controls.** Natural binary; Gray code; random permutation; uniform channel; measured channel; same quantization levels, scales, and bytes; kernel decode overhead.

**Metrics.** Expected fault distortion; task loss under injected faults; latency; decode instructions; storage overhead.

**Falsifier.** No permutation beats natural encoding on held-out channels, or lookup/decode cost erases reliability benefit.

**Closest work / novelty.** RoR 2026, LLMFI 2026, gguf-faultscope repository, BFAVerifier, BFAgMPQ; none of the inspected summaries establishes this exact codeword-assignment method. — HIGH_RISK_HIGH_THEORY

#### AC02 — The optimal protection budget should be split between scale metadata and packed payload bits (P1)

**Hypothesis.** At a fixed redundancy budget, protecting a small number of scale metadata bits can prevent more expected model damage than protecting the same number of payload bits, but the tradeoff varies by quantization format and tensor layout.

**Mechanism.** A scale bit can affect an entire block of weights, whereas a payload bit typically changes one or a few quantized values. Their fan-out and numerical impact differ.

**Prediction.** Expected task damage per protected bit will be highly format-dependent and will correlate with block size, scale exponent position, and activation sensitivity.

**Experiment.** Use format parsers to enumerate metadata/payload roles; inject stratified faults in a software harness; compare parity, replication, range checks, and extra precision.

**Controls.** Uniform bit protection; random bit protection; format-native ECC; same redundancy bytes; multiple tensor types.

**Metrics.** Failures prevented per redundancy byte; task accuracy under fault channel; detection precision/recall; load-time overhead.

**Falsifier.** Metadata protection is not more cost-effective than payload protection after measuring actual fault rates and format layout.

**Closest work / novelty.** gguf-faultscope documents scale exponent fan-out; SAVE and LLMFI; this hypothesis tests budget allocation rather than re-measuring bit-flip sensitivity. — MODERATE

#### AC03 — Burst errors interact with packed-weight adjacency and can create correlated functional damage (P1)

**Hypothesis.** Two or more errors within the same packed word or neighbouring quantization block can cause more damage than independent single-bit events with the same expected number of corrupted values.

**Mechanism.** Packed low-bit formats share scales, group metadata, and kernel access patterns. Burst errors can hit correlated channels or a scale and its payload together.

**Prediction.** The task-loss distribution under burst faults will have a heavier tail than an independent-error model predicts, with dependence on packing order and tensor structure.

**Experiment.** Inject matched-count independent and burst-correlated errors into packed checkpoints; stratify by tensor, group boundary, and physical word; evaluate output/task failures.

**Controls.** Same number of flipped bits; random independent errors; within-word and cross-word bursts; scale-only and payload-only.

**Metrics.** Tail task-loss quantiles; hard-failure rate; correlated activation error; risk per byte.

**Falsifier.** Burst and independent fault distributions are indistinguishable after matching the number and type of corrupted bits.

**Closest work / novelty.** LLMFI and gguf-faultscope study bit flips; this focuses on correlated burst channels and packing locality. — MODERATE

#### AC04 — Quantization group size controls the fan-out of scale corruption and reliability risk (P1)

**Hypothesis.** Smaller groups reduce the number of weights affected by a scale fault, but may increase scale count and total metadata exposure; therefore reliability versus group size is non-monotonic.

**Mechanism.** Group size trades scale fan-out against metadata population. A scale fault can affect many weights; more groups create more scale fields.

**Prediction.** There will be a format-specific group-size optimum minimizing expected task damage at fixed effective bits.

**Experiment.** Sweep group sizes and scale formats while holding effective checkpoint bytes constant; measure both ordinary quantization loss and injected-fault loss.

**Controls.** Same model, bitwidth, kernel, actual bytes, and fault channel; scale-bit protection and no-protection conditions.

**Metrics.** Expected task damage; fault exposure; scale count; effective bpw; throughput.

**Falsifier.** Reliability improves monotonically with group size or is fully explained by ordinary quantization distortion.

**Closest work / novelty.** gguf-faultscope notes 32/256-weight scale sharing; generic group-size quantization studies. — MODERATE

#### AC05 — Fault-aware bit allocation should optimize expected task loss rather than layer sensitivity alone (P0)

**Hypothesis.** A joint score combining quantization distortion, fault-channel exposure, activation-weighted sensitivity, and failure severity will allocate precision/protection more effectively than layer-wise bit-flip sensitivity or ordinary PTQ sensitivity alone.

**Mechanism.** The same bit flip has different probability and consequence depending on storage role, scale fan-out, tensor activation, and downstream task.

**Prediction.** A risk-weighted allocation will dominate single-axis sensitivity at equal bytes and equal fault model, especially on tasks with high-cost silent failures.

**Experiment.** Construct an expected-risk objective and compare allocations on at least two model families and two packed formats; evaluate nominal and faulted inference.

**Controls.** Uniform; quantization-only sensitivity; bit-flip-only sensitivity; random; scale-only protection; exact-byte matching.

**Metrics.** Expected task loss under fault channel; nominal task accuracy; bytes; throughput; risk calibration.

**Falsifier.** Joint score does not improve risk/byte or sacrifices unacceptable nominal quality.

**Closest work / novelty.** BFAgMPQ (DNN layer sensitivity); RoR (rotation defense); gguf-faultscope (format-specific fault exposure). — HIGH_POTENTIAL

#### AC06 — A small redundancy code can outperform spending the same bytes on higher numerical precision (P1)

**Hypothesis.** Under realistic memory fault rates, a small parity or redundant metadata budget can improve expected deployed quality more than using those bytes to increase all weights by a fraction of a bit.

**Mechanism.** Higher precision reduces rounding error but does not necessarily protect against catastrophic metadata corruption. Redundancy targets fault probability, while precision targets quantization distortion.

**Prediction.** There will be a crossover fault-rate threshold at which redundancy dominates extra precision in expected task utility.

**Experiment.** Compare W3.5/W4/W4.5-style effective storage with parity, replication, scale range checks, and mixed protection; compute crossover curves.

**Controls.** No protection; extra precision; ECC; selective scale protection; same total bytes and hardware path.

**Metrics.** Expected utility under fault rate; nominal quality; bytes; load-time cost; recovery rate.

**Falsifier.** No realistic fault-rate regime gives a Pareto improvement over extra precision or existing ECC.

**Closest work / novelty.** gguf-faultscope range check; SAVE; memory reliability work; no same-byte PTQ-versus-redundancy Pareto comparison found. — MODERATE_HIGH

#### AC07 — Quantization-group syndromes can detect silent corruption with lower overhead than full checkpoint checksums (P2)

**Hypothesis.** A compact per-group syndrome built from scale ranges and low-cost moments can detect a useful fraction of runtime-corrupt quantization groups without reading or hashing the full model payload.

**Mechanism.** Most bit corruptions produce structured deviations in code histograms, scale ranges, or group moments. A small stored signature can detect deviations before they propagate to outputs.

**Prediction.** A two-stage detector will achieve a useful detection/false-alarm tradeoff at much lower load-time and runtime overhead than full checksum verification.

**Experiment.** Inject faults into quantized groups; compare CRC/checksum, scale-range guard, moment syndrome, and combined detector; test across formats.

**Controls.** Random faults; scale and payload faults; natural checkpoint-to-checkpoint variation; no-fault files.

**Metrics.** Detection recall; false-positive rate; bytes of metadata; verification time; undetected task loss.

**Falsifier.** Syndromes add little beyond scale-range checks or false positives/overhead are too high.

**Closest work / novelty.** gguf-faultscope's scale-range guard; SAVE; checksum/ECC literature. — HIGH_RISK_SYSTEMS

### Group D — Context–prior arbitration

#### AD01 — Quantization shifts the layer at which contextual evidence is overwritten by parametric prior (P0)

**Hypothesis.** In knowledge-conflict prompts, PTQ changes the depth at which context-supported evidence loses to the model's parametric prior; this shift can occur even when final accuracy and average NLL change little.

**Mechanism.** Recent mechanistic work reports that contextual evidence can become linearly readable in middle layers but be suppressed in late layers before generation. Quantization may perturb this late arbitration pathway.

**Prediction.** Layerwise context-versus-prior logit margins will show a bitwidth-dependent reversal onset or amplitude, not captured by final answer accuracy alone.

**Experiment.** Use matched factual, counterfactual, fictional, and contradictory-context prompts. Record layerwise logit lens/probes for context and prior answers in FP and quantized models.

**Controls.** Context-only and prior-only prompts; matched plausibility; prompt order swaps; no-context baseline; same decoder.

**Metrics.** Reversal layer; context-prior margin trajectory; faithfulness; off-target response rate; confidence.

**Falsifier.** No reproducible layerwise reversal change under quantization, or changes are fully explained by global logit calibration.

**Closest work / novelty.** Knowing Without Saying (arXiv Dec 1 2026); ContextConflict EMNLP 2026; Does Quantization Erode Grounding? GroundLM 2026. — HIGH_POTENTIAL_MECHANISM

#### AD02 — Late-layer precision has higher leverage for evidence faithfulness than generic layer sensitivity predicts (P0)

**Hypothesis.** Protecting selected late-layer components that carry context-versus-prior arbitration can preserve contextual faithfulness more efficiently than protecting layers ranked by perplexity or Hessian sensitivity.

**Mechanism.** If evidence is represented upstream but suppressed by a late output pathway, generic local reconstruction scores may miss the causal leverage of the final layers.

**Prediction.** A context-prior contrastive sensitivity score will identify a sparse late-layer subset whose protection improves evidence-following at matched bytes.

**Experiment.** Ablate and selectively protect final MLP, attention output, and unembedding components; compare against generic PTQ sensitivity and uniform mixed precision.

**Controls.** Same bytes; same prompts; random layer protection; PPL-ranked protection; context-only versus conflict prompts.

**Metrics.** Contextual faithfulness per byte; reversal margin; NLL; general capability; latency.

**Falsifier.** Late-layer protection does not outperform generic sensitivity or gains fail on held-out conflict types.

**Closest work / novelty.** Knowing Without Saying; generic mixed precision; GroundLM quantization audit. — HIGH_POTENTIAL

#### AD03 — Final MLP and unembedding quantization have separable effects on late evidence reversal (P1)

**Hypothesis.** The late-layer reversal is not a single failure mode: final MLP quantization may suppress evidence representation, while unembedding quantization may change which represented answer wins.

**Mechanism.** Hidden-state evidence availability and output-head score geometry are distinct stages. Quantization can perturb either or both.

**Prediction.** Layer-isolated quantization will produce distinct signatures: representation-margin collapse versus readout-margin inversion.

**Experiment.** Quantize final MLP blocks and output head separately and jointly; compare hidden-state probes, logit margins, and answer faithfulness.

**Controls.** Earlier-layer quantization; matched bytes; unembedding-only and MLP-only; output bias/temperature controls.

**Metrics.** Probe decodability; final logit margin; reversal rate; task faithfulness.

**Falsifier.** Isolated component quantization produces indistinguishable signatures or no reproducible effect.

**Closest work / novelty.** Knowing Without Saying; Why Does PTQ Work? LM-head geometry; Silenced Tokens. — MODERATE_HIGH

#### AD04 — Evidence order bias changes under quantization even when the evidence set is unchanged (P1)

**Hypothesis.** PTQ changes primacy/recency sensitivity when multiple passages conflict, creating a quantization-by-position interaction not predicted by single-passage grounding scores.

**Mechanism.** Position-dependent attention and late-layer arbitration determine which evidence is surfaced. Quantization perturbs relative passage representations and may shift position bias.

**Prediction.** Swapping passage order while holding facts fixed will induce different answer-flip rates across bitwidths; effects may differ for early versus late evidence.

**Experiment.** Use paired prompts with the same evidence set in reversed order and controlled positions; vary conflict type and passage length.

**Controls.** Single passage; duplicated evidence; random order; equal token counts; same context window.

**Metrics.** Order-induced flip rate; passage attribution; context-prior margin; confidence.

**Falsifier.** Position effects do not interact with quantization after length and content controls.

**Closest work / novelty.** ContextConflict EMNLP 2026 reports earlier-evidence preference; no direct quantization interaction found in bounded search. — MODERATE

#### AD05 — Conflict type determines which quantization components cause evidence-following failures (P1)

**Hypothesis.** Factual, temporal, inferential, granularity, perspective, and ambiguity conflicts have different quantization sensitivity because they rely on different internal computations.

**Mechanism.** A model may resolve direct factual contradictions through retrieval-like recall but resolve inferential or temporal conflicts through multi-step composition; the same precision loss need not affect them equally.

**Prediction.** Quantization effects will be heterogeneous across conflict classes and will align with distinct layerwise margin trajectories.

**Experiment.** Use a balanced conflict taxonomy with matched difficulty and evidence length; measure each conflict class across bitwidths and quantizers.

**Controls.** Matched factual/non-conflict items; equal token length; prompt template; judge calibration and human-adjudicated subset.

**Metrics.** Per-class accuracy; faithfulness; confidence calibration; layerwise margin; interaction effect.

**Falsifier.** No stable conflict-class interaction across model families or effects vanish after difficulty matching.

**Closest work / novelty.** ContextConflict EMNLP 2026; Does Quantization Erode Grounding?; PRISM knowledge-source decomposition. — MODERATE_HIGH

#### AD06 — Parametric-prior strength predicts whether quantization causes evidence override or off-target collapse (P1)

**Hypothesis.** The effect of PTQ depends on how strongly the model's parametric prior supports the conflicting answer; low plausibility evidence and strong priors may cause a different failure mode than unfamiliar counterfactual facts.

**Mechanism.** Quantization perturbs both evidence and prior pathways. Their relative strength, not only the magnitude of quantization error, determines which answer survives.

**Prediction.** A measured prior-strength score will interact with bitwidth to predict context-following, prior restoration, and off-target output separately.

**Experiment.** Construct prompts with graded prior familiarity/popularity and controlled evidence reliability; include fictional entities to separate familiarity from plausibility.

**Controls.** Matched surface forms; prior-only response; evidence-only response; prompt-order controls; human validation of evidence.

**Metrics.** Prior strength; answer source; context-prior margin; off-target rate; abstention.

**Falsifier.** Prior-strength interaction is not reproducible or is merely a prompt-length/frequency confound.

**Closest work / novelty.** Context-memory conflict literature; Knowing Without Saying; GroundLM quantization audit. — MODERATE

#### AD07 — Evidence-preserving PTQ can protect late arbitration margins under a fixed storage budget (P0)

**Hypothesis.** A quantization objective that preserves the margin between context-supported and prior-supported answers at selected late layers can improve contextual faithfulness more efficiently than generic output reconstruction.

**Mechanism.** The critical object is not every hidden activation but the contrastive direction separating the evidence answer from the prior answer at the layer where late reversal occurs.

**Prediction.** A contrastive margin objective will reduce late reversals and off-target outputs at equal bytes without requiring full QAT.

**Experiment.** Estimate evidence/prior directions on calibration prompts; apply layer-selective precision or local error compensation; validate on held-out conflict categories and model families.

**Controls.** Generic layer sensitivity; PPL objective; full-precision; random protected layers; equal bytes; held-out conflict types.

**Metrics.** Faithfulness per byte; reversal rate; task accuracy; off-target rate; actual memory and latency.

**Falsifier.** No improvement over generic sensitivity or gains fail on held-out contexts / degrade general knowledge materially.

**Closest work / novelty.** Knowing Without Saying provides mechanism; GroundLM provides quantization audit; ContextConflict provides taxonomy. — HIGH_POTENTIAL

### Group E — Causal self-explanation fidelity

#### AE01 — Answer accuracy and causal explanation fidelity can diverge under quantization (P0)

**Hypothesis.** A quantized model can preserve its final answer while its self-explanation becomes less faithful to the actual causal features supporting that answer.

**Mechanism.** The output decision and generated explanation may use partially distinct pathways. Quantization can preserve the top answer while changing the rationale distribution.

**Prediction.** On tasks with known causal structure, answer agreement will remain high in some settings while intervention-based explanation fidelity drops.

**Experiment.** Use synthetic rule tasks and controlled evidence QA with known causal variables. Compare explanations before and after interventions that remove or alter one causal feature.

**Controls.** Full-precision explanations; answer-only; explanation-only prompts; shuffled rationales; matched answer accuracy.

**Metrics.** Causal feature coverage; counterfactual explanation consistency; unsupported-claim rate; answer accuracy.

**Falsifier.** Explanation fidelity changes only when answer accuracy changes, or measures fail human/ground-truth validation.

**Closest work / novelty.** Can LLMs Still Explain Themselves? Findings EMNLP 2026 measures NLE/counterfactual quality and faithfulness; this targets intervention-based causal fidelity. — HIGH_RISK_EXTENSION

#### AE02 — Counterfactual explanation consistency is more sensitive to PTQ than explanation fluency (P1)

**Hypothesis.** Quantization may leave explanation fluency and coherence largely intact while making explanations less consistent with how the model's answer changes under controlled counterfactual interventions.

**Mechanism.** Surface quality metrics reward plausible text, whereas causal fidelity requires the explanation to track the model's actual input-output dependency.

**Prediction.** Human-rated fluency will correlate weakly with intervention consistency; the latter will reveal quantization damage missed by standard NLE metrics.

**Experiment.** Generate paired explanations for x and counterfactual x' where one evidence feature changes; score whether the explanation updates the corresponding claim and preserves unaffected claims.

**Controls.** Same model and prompt; matched answer correctness; generic NLE quality judge; human adjudication; random counterfactual swaps.

**Metrics.** Counterfactual consistency; claim-level precision/recall; fluency; answer agreement.

**Falsifier.** Intervention consistency is fully explained by fluency or answer correctness, or annotation reliability is poor.

**Closest work / novelty.** Self-explanation quantization study; counterfactual explanation literature. — MODERATE_HIGH

#### AE03 — Quantization changes which evidence features explanations attribute as decisive (P1)

**Hypothesis.** Low-bit quantization can systematically shift attribution in generated explanations toward salient but non-causal features, even when the answer remains correct.

**Mechanism.** Small changes in hidden representations can alter the model's verbalized feature ranking; language-model explanations may rationalize correlates rather than causal evidence.

**Prediction.** At matched answer correctness, quantized explanations will show higher attribution to spurious correlated features than full precision on controlled synthetic tasks.

**Experiment.** Create tasks with causal and spurious features whose correlation can be reversed at test time. Compare explanation claims with known data-generating rules.

**Controls.** Feature-correlation reversal; answer-matched subset; shuffled rationale; full-precision model; independent verifier.

**Metrics.** Causal attribution precision; spurious feature mention rate; counterfactual robustness; answer accuracy.

**Falsifier.** No spurious attribution increase or the effect is explained by answer changes / prompt wording.

**Closest work / novelty.** Self-explanation quantization study; causal explanation and shortcut learning literature. — MODERATE

#### AE04 — Quantization compresses explanation granularity before it changes the final decision (P2)

**Hypothesis.** As precision falls, explanations may omit intermediate causal steps or merge distinct factors before answer accuracy degrades, creating a leading indicator of latent reasoning loss.

**Mechanism.** The model may retain the final discriminative direction while losing resolution in intermediate representational distinctions needed to verbalize a faithful causal chain.

**Prediction.** Claim-level granularity and step completeness will degrade at a higher bitwidth than final answer accuracy on selected controlled tasks.

**Experiment.** Use tasks with a known multi-factor causal chain and annotate each required intermediate claim; compare explanations across precision levels.

**Controls.** Length-normalized explanations; same answer correctness; prompt templates; independent human annotation.

**Metrics.** Causal step recall; factor distinction score; explanation length; final accuracy.

**Falsifier.** Granularity changes only reflect shorter outputs or do not precede answer degradation.

**Closest work / novelty.** Self-explanation quantization study; explanation quality literature. — EXPLORATORY

#### AE05 — Quantization miscalibrates confidence in the model's own explanations independently of answer confidence (P1)

**Hypothesis.** The confidence expressed in an explanation can become miscalibrated relative to its causal support, even when the model's answer confidence remains calibrated.

**Mechanism.** Explanation generation is a second prediction task with different uncertainty; PTQ may perturb its token distribution and claim selection differently from the answer head.

**Prediction.** Explanation confidence error will rise independently of answer ECE and will predict unsupported claims.

**Experiment.** Collect confidence statements and claim-level support labels under controlled tasks; compare answer ECE and explanation-support calibration.

**Controls.** No confidence prompt; calibrated answer-only model; human support labels; matched answer correctness.

**Metrics.** Explanation ECE; unsupported-claim risk; answer ECE; Brier score.

**Falsifier.** Explanation calibration is fully explained by answer confidence or confidence elicitation is unstable.

**Closest work / novelty.** Self-explanation quantization study; generic quantized model calibration. — MODERATE

#### AE06 — Explanation and prediction pathways have different quantization sensitivity profiles (P2)

**Hypothesis.** Layer/component sensitivity for answer prediction does not necessarily predict sensitivity for explanation faithfulness; the two outputs may depend on partially distinct circuits.

**Mechanism.** The explanation is generated autoregressively after the answer and can recruit additional circuits, token-level associations, and post-hoc narrative patterns.

**Prediction.** Layerwise ablation/precision sweeps will reveal components whose quantization changes explanation fidelity while leaving answer accuracy relatively stable, and vice versa.

**Experiment.** Perform component-wise quantization or selective protection on matched tasks; record answer and explanation outcomes separately.

**Controls.** Same precision budget; answer-only prompts; explanation-only prompts; random layer controls; same decoding.

**Metrics.** Sensitivity correlation between answer and explanation; causal-fidelity change; task accuracy; memory cost.

**Falsifier.** Answer and explanation sensitivity rankings are highly correlated across all tested models.

**Closest work / novelty.** Self-explanation quantization study; general mechanistic interpretability. — HIGH_RISK

#### AE07 — Causal-fidelity-aware PTQ can preserve explanations without optimizing for stylistic similarity (P0)

**Hypothesis.** A quantization objective built from intervention-consistent explanation claims can preserve causal fidelity more efficiently than distilling surface-form explanations from the full-precision model.

**Mechanism.** Matching teacher wording may preserve stylistic patterns without preserving causal dependencies. Contrastive interventions supply a task-level signal about which claims should change and which should remain invariant.

**Prediction.** Intervention-based explanation constraints will improve causal-fidelity/byte Pareto performance over teacher-text imitation and generic PTQ.

**Experiment.** Build a small synthetic causal task suite, derive intervention pairs, and optimize a sparse layer/precision budget using claim-level consistency loss.

**Controls.** Teacher explanation imitation; answer-only loss; random claim constraints; equal bytes; human adjudication.

**Metrics.** Causal fidelity; explanation quality; answer accuracy; bytes; latency.

**Falsifier.** No improvement over teacher imitation at equal bytes, or causal metrics are not reliable / transferable.

**Closest work / novelty.** Can LLMs Still Explain Themselves? evaluates NLE/counterfactual faithfulness, not the proposed intervention-conditioned PTQ objective. — HIGH_RISK_HIGH_VALUE

## 6. Priority tests

### T01 — Reproduce and extend output-head reachability

**Hypotheses:** AA01;AA02

**Objective:** Reproduce silenced-token counts and test whether a signed convex-hull margin predicts the first bitwidth at which a token becomes non-argmaxable.

**Protocol:** Three model families; FP, W8, W6, W4, W3; RTN plus one calibrated PTQ; sampled vocab with exact/certified bounds; exclude padding and special-token subsets separately.

**Controls:** Frequency, row norm, tokenizer padding, random row permutation, quantizer and group-size controls.

**Metrics:** Silenced-token count; margin AUROC; bitwidth-threshold prediction error; per-script rates.

**Kill:** Margin does not beat frequency/norm baselines on held-out model/token subsets.

**Gate:** CPU geometry first; GPU confirmatory only after approval.

### T02 — Tied-embedding dual-use conflict

**Hypotheses:** AA03;AA07

**Objective:** Determine whether quantization settings preserving input embedding geometry can still destroy output-head reachability, and whether a joint objective can improve both.

**Protocol:** Compare tied/untied checkpoints and input-only, output-only, joint constrained quantization under exact byte matching.

**Controls:** Same quantizer, group size, scales, actual bytes; frequency and norm protection.

**Metrics:** Embedding neighbour recall; output reachability; NLL; task accuracy; latency.

**Kill:** No input/output tradeoff or no Pareto gain from joint constraints.

**Gate:** Small checkpoint first; no new model training.

### T03 — Global versus grammar-conditional token geometry

**Hypotheses:** AA05;AB01

**Objective:** Test whether global output-head reachability predicts legal-token ranking after grammar masks.

**Protocol:** Capture logits and parser states for JSON/EBNF/regex; compare full-vocabulary margins with legal-set margins under FP and PTQ.

**Controls:** Same grammar and prefix; random legal masks matched by size; unconstrained generation.

**Metrics:** Legal-set argmax agreement; conditional KL; semantic exact match.

**Kill:** Global metrics predict legal-state failures equally well.

**Gate:** CPU logit analysis plus small GPU generation.

### T04 — Grammar-state coverage calibration

**Hypotheses:** AB02;AB06;AB07

**Objective:** Compare random calibration with state-balanced and transition-balanced calibration at equal token budgets.

**Protocol:** Train/dev schemas disjoint by family; cover common and rare parser states; use frozen quantizer and held-out grammars.

**Controls:** Equal calibration tokens, model, quantizer, and byte budget; no test grammar leakage.

**Metrics:** Conditional KL; legal transition error; semantic task success; calibration cost.

**Kill:** No held-out gain over random calibration or gain depends on schema leakage.

**Gate:** CPU state coverage before GPU.

### T05 — Syntactic validity versus semantic correctness

**Hypotheses:** AB03;AB04;AB05

**Objective:** Measure whether guided decoding hides quantization errors by preserving syntax while changing semantic values or transitions.

**Protocol:** Use typed JSON schemas with hidden values and controlled legal branching; evaluate parser, type, relation, and end-task correctness separately.

**Controls:** FP guided decoding; quantized guided decoding; unconstrained generation; same schema and decoder.

**Metrics:** Parse success; field-level exact match; dead-end probability; semantic severity.

**Kill:** Syntax and semantics degrade proportionally or no semantic drift occurs.

**Gate:** CPU validators + modest GPU inference.

### T06 — Channel-aware codeword assignment toy-to-format bridge

**Hypotheses:** AC01

**Objective:** Validate whether a codeword permutation optimized for an asymmetric bit-error channel lowers expected numeric distortion without changing quantization levels.

**Protocol:** Start from the included 4-bit synthetic diagnostic; extend to empirical occupancy and bit-error channels measured from real packed formats; benchmark natural, Gray, random, and optimized mappings.

**Controls:** Same codebook values, scale, group size, payload bits; multiple random seeds; decode-cost accounting.

**Metrics:** Expected fault distortion; empirical injected-fault distortion; LUT/kernel overhead.

**Kill:** Gain disappears on held-out channels or decode cost exceeds reliability benefit.

**Gate:** CPU only until real format parser is pinned.

### T07 — Scale metadata versus payload fault budget

**Hypotheses:** AC02;AC04

**Objective:** Estimate the marginal benefit of protecting scale bits versus payload bits across group sizes and formats.

**Protocol:** Stratified software fault injection by bit role; hold number of protected bits and total redundancy constant.

**Controls:** Uniform protection; random protection; native checksum/ECC; identical model and format.

**Metrics:** Failures prevented per protected byte; task-loss tail; detection rate.

**Kill:** Metadata protection is not more cost-effective once real fault rates are measured.

**Gate:** CPU parser first; GPU inference after admission.

### T08 — Fault-aware storage Pareto frontier

**Hypotheses:** AC05;AC06;AC07

**Objective:** Compare precision, codeword remapping, parity, and scale guards at the same total storage budget.

**Protocol:** Build a factorial design with nominal quantization error and fault-channel loss as separate axes; test on two formats and two model sizes.

**Controls:** Exact total bytes; same backend; no-fault and faulted runs; independent fault seeds.

**Metrics:** Expected utility; worst-case task loss; storage overhead; throughput.

**Kill:** No strategy dominates simple extra precision or native ECC under realistic fault rates.

**Gate:** Only after T06/T07 pass.

### T09 — Layerwise late-reversal tracing

**Hypotheses:** AD01;AD03

**Objective:** Test whether PTQ changes the layer at which context-supported evidence is overwritten by parametric prior.

**Protocol:** Matched conflict prompts; record per-layer logits/probes for context and prior answers under FP and PTQ; include at least two architectures.

**Controls:** Context-only, prior-only, factual and counterfactual prompts; no-context; same decoder.

**Metrics:** Reversal layer; context-prior margin; faithfulness; off-target response rate.

**Kill:** No reproducible layerwise effect beyond global logit calibration.

**Gate:** Requires pinned model and probe protocol.

### T10 — Late-layer selective protection at equal bytes

**Hypotheses:** AD02;AD07

**Objective:** Test whether protecting evidence-arbitration components improves faithfulness more than generic sensitivity allocation.

**Protocol:** Compare late-layer contrastive score, PPL/Hessian score, activation score, uniform and random precision policies.

**Controls:** Exact byte matching; same quantizer; held-out conflict types; measure general knowledge retention.

**Metrics:** Faithfulness per byte; reversal rate; NLL; general capability; latency.

**Kill:** No Pareto gain or gains do not transfer to held-out conflict types.

**Gate:** Only after T09 identifies a mechanism.

### T11 — Conflict taxonomy, order, and prior-strength factorial

**Hypotheses:** AD04;AD05;AD06

**Objective:** Separate quantization effects on evidence position, conflict type, and parametric prior strength.

**Protocol:** Factorial matched dataset with reversed evidence order, graded prior familiarity, and factual/temporal/inferential/granularity conflicts.

**Controls:** Equal length/difficulty; human-verified evidence; matched prompt templates; model-family holdout.

**Metrics:** Per-class faithfulness; order-induced flips; prior override; abstention; confidence calibration.

**Kill:** Interactions vanish after difficulty and position controls.

**Gate:** Dataset validation before model runs.

### T12 — Intervention-based causal self-explanation benchmark

**Hypotheses:** AE01;AE02;AE03;AE07

**Objective:** Measure whether quantization changes explanations' causal fidelity independently of answer correctness and fluency.

**Protocol:** Use synthetic causal tasks with known rules and paired interventions; annotate which claims should change and which should remain invariant.

**Controls:** FP vs PTQ; answer-matched subset; teacher-text imitation; shuffled rationale; human adjudication.

**Metrics:** Causal feature precision/recall; counterfactual consistency; unsupported-claim rate; answer accuracy.

**Kill:** Metric reliability is low or explanation fidelity is fully explained by answer accuracy/fluency.

**Gate:** CPU benchmark pilot before GPU.

## 7. Method ranking (subjective research triage)

Scoring is an internal prioritization aid, not an empirical result. Weights: novelty 25%, importance 20%, evidence 20%, theory 15%, feasibility 10%, reproducibility 10%. High overlap and implementation risk remain explicit.

| Method | Score / 5 | Decision | Main caveat |
|---|---:|---|---|
| LEP-PTQ | 3.90 | PILOT_CANDIDATE_3 | High due recent mechanism paper |
| FCA-PTQ | 3.87 | PILOT_CANDIDATE_1 | High |
| VocabReach-PTQ | 3.87 | PILOT_CANDIDATE_2 | High overlap with new silenced-token paper |
| GSA-PTQ | 3.75 | RESERVE_CANDIDATE | Moderate |
| CEF-PTQ | 3.33 | DEFER | High operationalization risk |

**Provisional three candidates for later admission:** FCA-PTQ, LEP-PTQ, VocabReach-PTQ. GSA-PTQ is reserve. This ranking does not change the original M04 pilot authorization or identify a main method.

## 8. State and next action

- Step 5: hypothesis expansion completed for this round; official LLM pilots remain BLOCKED.
- GPU hours used in Round 5: 0. No checkpoint downloads, no LLM evaluation, no hardware fault injection.
- Original M04-03/M04-02/M04-01 pilot designs and caps remain authoritative. Round 5 methods are design-only candidates pending explicit admission, pinned baselines, model/data hashes, and budget approval.
- Do not move to Step 6. First satisfy remote GPU admission and complete the existing M04 gates; then decide whether to amend scope for any Round 5 candidate.

## 9. Source audit

### S01 — Estimating Silenced Tokens in Quantized LLMs

**Status/date:** arXiv:2611.29536; source page reports acceptance to Findings EACL 2027 — 2026-11-22

**Covered:** Defines a token as silenced when no hidden state can make it the strict output argmax; uses convex-hull geometry and certified bounds; reports script-skewed effects.

**Boundary:** Do not claim token silencing or convex-hull diagnosis as new. VocabReach must add a byte-budgeted quantizer, surface-form/protocol impact, or a new certificate.

**Source:** https://arxiv.org/abs/2611.29536

**Verification:** Primary abstract plus paper summaries; full code audit pending

### S02 — Why Does Post-Training Quantization Work?

**Status/date:** arXiv:2609.11716 — 2026-09-10

**Covered:** Explains partial error cancellation across layers and LM-head geometry preserving high-ranked token scores.

**Boundary:** Do not claim generic error cancellation or LM-head geometry as new. Separate reachability margin and constrained support preservation.

**Source:** https://arxiv.org/abs/2609.11716

**Verification:** Primary abstract/search record; full proof audit pending

### S03 — Guided Decoding — TensorRT Edge-LLM

**Status/date:** Official technical documentation — Current documentation

**Covered:** Grammar masks illegal tokens and supports JSON schema, regex, EBNF, structural tags, and constrained generation.

**Boundary:** The runtime constraint itself is not new. GSA-PTQ must show quantization changes conditional distributions among legal tokens and improve them at equal bytes.

**Source:** https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/features/guided-decoding.html

**Verification:** Official documentation

### S04 — ChopChop: A Programmable Framework for Semantically Constraining the Output of Language Models

**Status/date:** ACM publication — 2026

**Covered:** Formal properties for constrained decoding under top-k/top-p and grammar monitors.

**Boundary:** Do not claim grammar-constrained decoding or parser-state masks as new; target quantization-specific conditional fidelity.

**Source:** https://doi.org/10.1145/3776708

**Verification:** Publisher/source excerpt

### S05 — Rotated Robustness: A Training-Free Defense against Bit-Flip Attacks on LLMs

**Status/date:** arXiv:2603.16382 — 2026-03-17

**Covered:** Uses orthogonal rotations to reduce bit-flip vulnerability by breaking alignment between sensitive weights and activation outliers.

**Boundary:** Do not claim rotation-based bit-flip robustness as new. FCA-PTQ changes codeword-to-level mapping and must include actual decode-cost accounting.

**Source:** https://arxiv.org/abs/2603.16382

**Verification:** Primary abstract

### S06 — Not All Errors Are Equal: A Systematic Study of Error Propagation in LLM Inference

**Status/date:** ICS 2026 proceedings — 2026

**Covered:** Fault injection across model tasks, memory/computation faults, data types and layer/stage sensitivity.

**Boundary:** Do not claim a generic LLM fault-injection study. Focus on codeword assignment and fault-channel-aware quantizer design.

**Source:** https://doi.org/10.1145/3797905.3800513

**Verification:** Proceedings abstract/excerpt

### S07 — gguf-faultscope

**Status/date:** Public GitHub repository; MIT license reported by GitHub metadata — Updated 2026-10-14

**Covered:** Measures single-bit corruption in GGUF quantized files, including scale exponent fan-out, payload bits, format exposure, and range-check mitigation.

**Boundary:** Do not reproduce its scale-range guard or claim first packed GGUF fault study. Test a new codeword assignment, burst model, or same-byte protection frontier.

**Source:** https://github.com/manunicholasjacob/gguf-faultscope

**Verification:** Repository README inspected through GitHub connector; commit not pinned

### S08 — SAVE: Software-Implemented Fault Tolerance for Model Inference against GPU Memory Bit Flips

**Status/date:** USENIX ATC 2025 — 2025

**Covered:** Selects vulnerable computations, allocates them to reliable memory, verifies asynchronously and recovers faults.

**Boundary:** Do not claim software fault tolerance generally. Distinguish weight-code representation from runtime allocation/verification.

**Source:** https://www.usenix.org/system/files/atc25-zheng.pdf

**Verification:** Primary paper abstract

### S09 — Verification of Bit-Flip Attacks against Quantized Neural Networks

**Status/date:** OOPSLA 2025 — 2025

**Covered:** Formal verification framework for bit-flip attacks against quantized neural networks.

**Boundary:** Formal soundness/verification is occupied; a codeword mapping method must compare against verified vulnerable parameter sets.

**Source:** https://doi.org/10.1145/3720471

**Verification:** Conference presentation/source record

### S10 — Bit flip attack-guided mixed-precision neural network quantization

**Status/date:** Knowledge-Based Systems — 2026-01-15

**Covered:** Uses layerwise bit-flip sensitivity and evolutionary search to assign mixed precision, with recovery training on vision datasets.

**Boundary:** Do not claim first bit-flip-guided mixed precision. Differentiate LLM-specific packed code assignment and same-byte risk-aware objectives.

**Source:** https://www.sciencedirect.com/science/article/pii/S0950705125018490

**Verification:** Publisher abstract

### S11 — Large Language Models in Resolving Contextual Knowledge Conflicts

**Status/date:** EMNLP 2026 — 2026-10

**Covered:** Introduces ContextConflict with six conflict types; finds positional preference for earlier evidence and proposes a steering method.

**Boundary:** Do not claim a new context-conflict taxonomy or evidence-order effect. Test the interaction of PTQ with these mechanisms.

**Source:** https://aclanthology.org/2026.emnlp-main.918/

**Verification:** ACL Anthology primary page

### S12 — Knowing Without Saying: How Contextual Evidence Survives but Fails to Surface in Transformers

**Status/date:** arXiv:2612.00761 — 2026-12-01

**Covered:** Reports late-layer reversal: context evidence becomes readable in middle layers but can be suppressed by late layers before generation.

**Boundary:** The late-layer reversal mechanism is not new. LEP-PTQ must establish a quantization-specific causal interaction and a byte-matched preservation method.

**Source:** https://arxiv.org/abs/2612.00761

**Verification:** Primary arXiv abstract; full paper/code audit pending

### S13 — Does Quantization Erode Grounding? A Faithfulness Audit of On-Device LLM Compression

**Status/date:** GroundLM 2026 workshop — 2026-10

**Covered:** Tests contextual faithfulness across seven GGUF precisions on two 3B models; reports stable faithfulness down to 5 bits and off-target responses below that.

**Boundary:** Do not claim quantization's general grounding effect as new. Extend with internal layerwise conflict mechanism and controlled causal interventions.

**Source:** https://aclanthology.org/2026.groundlm-1.16/

**Verification:** ACL Anthology primary page

### S14 — PRISM: A diagnostic framework for parametric recall degradation in quantized LLMs

**Status/date:** Discover Computing 2026 — 2026-10

**Covered:** Separates parametric recall, in-context evidence use and multi-hop comprehension under PTQ.

**Boundary:** Do not claim a general source-of-knowledge decomposition. D group focuses on conflict arbitration and late-layer readout.

**Source:** https://link.springer.com/article/10.1007/s10791-026-10580-5

**Verification:** Publisher abstract/excerpt

### S15 — Can Large Language Models Still Explain Themselves? Investigating the Impact of Quantization on Self-Explanations

**Status/date:** Findings of EMNLP 2026 — 2026-10

**Covered:** Measures NLE and counterfactual explanation quality/faithfulness across quantizers and bitwidths; reports moderate declines and user-study effects.

**Boundary:** Do not claim self-explanation quality or faithfulness under PTQ is unexplored. CEF-PTQ must add intervention-based causal fidelity and a distinct objective.

**Source:** https://aclanthology.org/2026.findings-emnlp.39/

**Verification:** ACL Anthology primary page

### S16 — Uncertainty Drives Social Bias Changes in Quantized LLMs

**Status/date:** ICLR 2026 / arXiv:2602.06181 — 2026-02-05

**Covered:** Shows quantization-induced individual response flips and subgroup-asymmetric bias shifts despite stable aggregate metrics.

**Boundary:** Social bias and subgroup fairness are occupied; this round intentionally does not duplicate fairness/safety hypotheses.

**Source:** https://arxiv.org/abs/2602.06181

**Verification:** Primary abstract

### S17 — Preserving Fairness and Safety in Quantized LLMs Through Critical Weight Protection

**Status/date:** Findings of ACL 2026 — 2026-07

**Covered:** Studies fairness/safety degradation across languages and proposes Critical Weight Protection.

**Boundary:** Do not claim fairness/safety weight protection as new; X safety-circuit hypotheses already exist in Round4.

**Source:** https://aclanthology.org/2026.findings-acl.993/

**Verification:** ACL Anthology primary page

### S18 — Edit the Model You Deploy: Quantization Weakens Knowledge Edits Through Their Conditioning

**Status/date:** Under review at ICLR 2027 — 2026

**Covered:** Studies quantization effects on closed-form knowledge edits and attributes degradation to upstream keys/downstream readout, not only rounding of the edited matrix.

**Boundary:** Model editability is deliberately excluded from this round because the new manuscript and prior registry N03/Y01/T01/T02 make it highly occupied.

**Source:** https://acceptodds.com/papers/iclr2027-32266

**Verification:** Secondary OpenReview listing; under-review status, not accepted

### S19 — Quantization and Numerical Reasoning: How Numerical Precision Affects Arithmetical Reasoning Capabilities of LLMs

**Status/date:** Findings of ACL 2025 — 2025

**Covered:** Provides theoretical analysis that low numerical precision can limit arithmetic reasoning.

**Boundary:** Numeric carry and arithmetic precision are already covered by prior hypothesis K08; excluded from this round.

**Source:** https://aclanthology.org/2025.findings-acl.3/

**Verification:** ACL Anthology primary page

### S20 — QSpec: Speculative Decoding with Complementary Quantization Schemes

**Status/date:** EMNLP 2025 — 2025

**Covered:** Combines low-precision joint quantization for drafting and higher-precision weight-only quantization for verification.

**Boundary:** Speculative decoding and draft-target error covariance are already in prior registry N01/N02; excluded from this round.

**Source:** https://aclanthology.org/2025.emnlp-main.240/

**Verification:** ACL Anthology primary page

### S21 — Draft Calibration for Speculative Decoding

**Status/date:** arXiv:2611.33111 — 2026-11-24

**Covered:** Post-hoc calibration matches draft and target distributions to improve acceptance length.

**Boundary:** Draft calibration is an adjacent recent direction; prior registry already includes draft-target covariance, so no new speculative-decoding group is proposed.

**Source:** https://arxiv.org/abs/2611.33111

**Verification:** Primary abstract

### S22 — Reliability Scaling Laws for Quantized Large Language Models

**Status/date:** TMLR 2026 / ICML SCALE workshop — 2026-07-12

**Covered:** Evaluates uncertainty, calibration, and robustness under 15 natural input perturbations; reports nonlinear reliability scaling and a 4-bit reliability peak.

**Boundary:** Generic input perturbation robustness is occupied; not repeated in this round.

**Source:** https://arxiv.org/abs/2607.10855

**Verification:** Primary abstract
