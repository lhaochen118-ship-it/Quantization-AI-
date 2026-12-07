# Step 5 — Round 6 / V8.6 | Functional Quantization

Ngày 07/12/2026. 36 giả thuyết mới (AF01–AK06), tổng registry Step5 = 283 (247+36), không phải 283 novelty claims. Đã đọc 5 CSV registry trong V8.5 (80+48+42+42+35), live controls và selected source evidence. Không đọc lại mọi tài liệu lịch sử hoặc full text/code của mọi đối thủ. 23 hồ sơ nguồn đối chiếu, gồm nguồn đã biết, abstract/excerpt, một README và documentation; không tuyên bố 23 paper mới hoặc full audit. Không có GPU, không official LLM runs, không chọn main/backup, không Step6. Scope amendment cần được phê duyệt trước khi cấp compute cho các hướng mới.

## 1. Diagnostic CPU (synthetic, not LLM)

Mỗi seed 0–9 sinh W_gate/W_up 64×32, W_down 32×64 ngẫu nhiên; W_up tương quan theo construction rho=0/0.8 với W_gate, 1536 activation vectors Gaussian với một channel x3. Split calibration 512 và dev 1024, cùng distribution. RTN symmetric W3/W4 per row, FP16 scales simulated, 7 clipping choices per branch; 49 pairs × 40 seed-condition cells = 1960 config evaluations; 120 selected-objective rows. No real packed format, no trained network, no task accuracy, no runtime comparison. Cal-only selection, exact output MSE on dev. Same pair pool; independent local objective separable; product/block arms use more computation than independent search, so not equal walltime. No final-test access claimed beyond not using any LLM dataset here. Rerun CSV SHA256 ba9bda74178985af3a343f2e12543a81afb0b39a472f2c7d7004f1fabedc1b5d identical.

| W bits | rho | Product improvement | Block improvement | Product wins / ties | Block wins / ties |
|---|---|---|---|---|---|
| 3 | 0 | 1.22% | 1.94% | 2 / 6 | 4 / 4 |
| 3 | 0.8 | 6.56% | 8.65% | 6 / 0 | 9 / 0 |
| 4 | 0 | 2.06% | 2.56% | 3 / 3 | 3 / 4 |
| 4 | 0.8 | 4.16% | 4.48% | 6 / 3 | 6 / 3 |

Improvement = mean over ten seeds of 1−MSE_method/MSE_independent; remaining seeds are losses. Seeds shared across conditions, no independent statistical claims. Block reconstruction beats product in mean improvement in all four cells, so product-only objective lacks support as new method; higher correlation condition is synthetic and not proof of causation in trained LLMs. Run diagnostic.py with OPENBLAS_NUM_THREADS=1. AF01 remains partial mechanism diagnostic, all LLM hypotheses untested. No other new CPU experiments.

## 2. Common protocol

Original V7 pilots M04-03, M04-02, M04-01 retain caps 12→36→72h. No new GPU allocation. 900h/week is user-reported unverified ceiling. New hypotheses are design-only, thresholds provisional and require preregistration. Use model revisions Qwen3-1.7B and Llama-3.2-3B where compatible, Qwen3-4B/Llama-3.2-3B-Instruct for instruction tasks; verify access/license, model, tokenizer, split and implementation hashes. Reproduce BF16, RTN, GPTQ/AWQ and closest available strong baseline before screen; if not available mark blocked, do not use a proxy as official reproduction. Freeze cal/select/dev/final splits at document/episode/template level; final locked. Compare same quantized tensor scope, actual serialized bytes (including all metadata), calibration tokens, search budget and decode settings; report forward/backward, wallclock and GPU cost separately. Use paired cluster bootstrap at document/episode/image-prompt level; repeat on two families and three calibration seeds if supported; no pooling layers/tokens as independent. Holm within preregistered primary family on confirmatory splits, exploratory secondary metrics labeled. Kill if upper CI below practical benefit; otherwise distinguish no effect from inconclusive. Thresholds in registry are screening targets, not verified thresholds. Report both accuracy and cost. Scope change must be explicit, not inferred from this document.

## 3. Proposed methods (conditional, not selected)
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

## 4. 12 priority tests
1. AF01: Gate–up product interaction
2. AF02: Gate derivative weighted sensitivity
3. AF06: Down projection nullspace of product error
4. AG01: Novel label binding vs prior labels
5. AG02: Permutation equivariance defect
6. AG06: Compositional rule transfer gap
7. AJ01: Intervention Jacobian mismatch
8. AJ02: Non-collinear intervention transport
9. AJ06: Response-preserving PTQ
10. AH01: Distortion–entropy antagonism
11. AI01: Cross-modal substitution asymmetry
12. AK01: Classifier-free guidance residual correlation
## 5. Suite schedule and budget (proposal only)
AF: pairwise gate/up legal codes, trace and exact block control; AG: synthetic label permutations, demonstrations and compositional rules; AH: CPU exact storage and tile coding first; AI: counterfactual VLM images; AJ: benign steering shared prefixes; AK: shared-latent conditional/unconditional diffusion. AF/AG/AJ share original LLM checkpoints but are not approved pilots. Their possible 12h each = 36h alternative screening tranche only after approved amendment/reallocation within the existing 900h, not additional to original 36h cheap tier; AH/AI/AK defer. Admission and existing original M04 gates first. No quota used or verified. Priority tests include deferred reserve entries for completeness, not scheduled.

## 6. Registry

### AF — Multiplicative computation / SwiGLU

#### AF01 · P0 · Gate–up product interaction

**Hypothesis:** Tương quan sai số giữa hai nhánh dự báo mức lợi ích của joint rounding vượt sai số riêng.

**Test:** Đo tích chéo thực tế trên SwiGLU, chọn 49 cặp clipping cùng grid; hold out documents và model.

**Controls:** Independent RTN/GPTQ, joint block reconstruction, shuffled residual matched norm.

**Metric / falsifier:** Dev block MSE và NLL; giảm regret ≥10% so independent và không thua block reconstruction; dừng method nếu block control ngang bằng.

**Prior registry / boundary:** E06,O06,U05; GPTQ, OmniQuant, activation denoising; generic joint reconstruction đã có.

#### AF02 · P0 · Gate derivative weighted sensitivity

**Hypothesis:** Sai số gate đáng ngại tại vùng abs(u SiLU'(g)) cao hơn tại vùng gate magnitude lớn.

**Test:** Chia bins theo derivative-weighted multiplier, quantize một nhánh, giữ nhánh kia dense; đo held-out.

**Controls:** Magnitude, activation norm, Hessian, random bins, block-output objective.

**Metric / falsifier:** Spearman held-out tăng ≥0.10 so strongest simple proxy; dừng nếu chỉ dự báo local MSE.

**Prior registry / boundary:** A02,E10; CAT, AWQ; directional weighting không mới.

#### AF03 · P1 · Gate sign and near-zero leakage

**Hypothesis:** Sai số tuyệt đối nhỏ có thể kích hoạt nhánh gần zero làm mất tính chọn lọc của MLP.

**Test:** Đo neuron output dense/quantized tại bins g gần zero và âm lớn, intervention giữ riêng gate.

**Controls:** Same residual norm, random channel, gate magnitude, dense and W-only.

**Metric / falsifier:** ΔNLL và false-activation energy; dừng nếu effect mất sau matching abs(u) và g.

**Prior registry / boundary:** E05,F01; SwiGLU, AWQ; SiLU không phải hard gate.

#### AF04 · P1 · Product tails under activation clipping

**Hypothesis:** Clipping riêng hai nhánh không dự báo được tail của tích; một joint scale strategy có thể giảm clipping tại cùng bytes.

**Test:** W4A4 factorial quantize gate/up/product, freeze scales, capture p99 and held-out losses.

**Controls:** SmoothQuant, OmniQuant, FPTQuant, legal fused epilogue, independent scales.

**Metric / falsifier:** Giảm p99 product error ≥10% và NLL không tăng quá 0.005; dừng nếu joint block baseline ngang.

**Prior registry / boundary:** U05,B03; FPTQuant, cuDNN fused SwiGLU; không claim kernel mới.

#### AF05 · P1 · Gate-conditioned sign cancellation

**Hypothesis:** Có thể giảm sai số block bằng chọn residual gate và up đối dấu tại trạng thái active, nhưng lợi ích mất khi trạng thái đổi.

**Test:** Match per-branch MSE, choose paired legal rounding from small grid; test active and inactive bins, cross-domain.

**Controls:** Random pairing, independent rounding, block reconstruction, fixed byte.

**Metric / falsifier:** Held-out NLL và cross-term covariance; dừng nếu không vượt joint block objective.

**Prior registry / boundary:** A01,E06,O06; CoopQ, OmniQuant, PTQ error cancellation; chỉ xét multiplicative intrablock.

#### AF06 · P1 · Down projection nullspace of product error

**Hypothesis:** Một phần lớn product error nằm trong near-nullspace của W_down nên product MSE xếp sai cấu hình.

**Test:** SVD W_down; compare rankings projected and unprojected product errors on same configs.

**Controls:** Full block MSE, random subspaces, GPTQ, activation-weighted loss.

**Metric / falsifier:** Top-k regret giảm ≥10% at equal profiling cost; dừng nếu full block MSE already sufficient.

**Prior registry / boundary:** A02,J05,H01; KernelQuant, CAT; không nhận generic nullspace mới.

### AG — In-context rule learning

#### AG01 · P0 · Novel label binding vs prior labels

**Hypothesis:** Quantization làm giảm khả năng học ánh xạ label tùy ý từ demonstration mạnh hơn ánh xạ quen thuộc.

**Test:** Tạo episodic classification với permutation nhãn mới mỗi episode; dùng single-token labels đã match frequency, zero-shot vs k-shot.

**Controls:** Dense, GPTQ, AWQ, same token length, no-demo and shuffled-demo.

**Metric / falsifier:** Difference-in-differences ≥3 pp across 2 families; dừng nếu chỉ do token frequency/reachability.

**Prior registry / boundary:** K07,AA01; ICL label binding, DPQ; không claim ICL fragility chung.

#### AG02 · P0 · Permutation equivariance defect

**Hypothesis:** Sau khi đổi tên toàn bộ nhãn nhất quán, quantized ICL ít equivariant hơn dense ngay cả khi accuracy trung bình bằng nhau.

**Test:** Đánh giá mọi permutation trên 3–4 labels; unpermute logits before comparing; split tasks by template.

**Controls:** Dense inherent defect, random token maps, no demos, output-head BF16 restore.

**Metric / falsifier:** Excess equivariance JS divergence và correctness; dừng nếu head restore xóa toàn bộ hoặc no excess.

**Prior registry / boundary:** K06,K07; Prompt invariance literature, silenced tokens; phần mới là excess conditional equivariance.

#### AG03 · P1 · Evidence count adaptation law

**Hypothesis:** Độ dốc cải thiện log odds khi tăng số demonstration đúng giảm khác với zero-shot degradation.

**Test:** Sweep k=0,1,2,4,8 with nested balanced episodes, control context length with neutral fillers.

**Controls:** Dense, matched-token random demos, AWQ/GPTQ, context position control.

**Metric / falsifier:** Slope interaction and few-shot accuracy; dừng nếu curve shift giải thích bằng constant logit bias.

**Prior registry / boundary:** K07,D07; Demos positional bias; shot scaling alone not novelty.

#### AG04 · P1 · Noisy demonstration influence asymmetry

**Hypothesis:** Quantization làm thay đổi relative influence của ví dụ đúng và sai trong cùng prompt.

**Test:** Counterfactually flip one demo label while keeping query and rest fixed, factorial precision and noise count.

**Controls:** Clean demos, position-balanced, dense, same label frequencies and length.

**Metric / falsifier:** Signed influence on correct label, robustness curve; dừng nếu difference disappears after dense competence matching.

**Prior registry / boundary:** K07,AD04; ICL order sensitivity; khác với evidence-prior conflict do episode-local rule.

#### AG05 · P1 · Rule reversal adaptation latency

**Hypothesis:** Khi rule đổi trong context, quantized model cần nhiều ví dụ hơn để bỏ rule cũ dù recency controls bằng nhau.

**Test:** Synthetic alternating mappings, vary change point and number of fresh demos; teacher forced labels.

**Controls:** Dense, same-length no-change, independent task resets, position counterbalance.

**Metric / falsifier:** Số demos để đạt 90% asymptote; dừng nếu effect entirely from position/length.

**Prior registry / boundary:** K07,AD01; In-context adaptation; không claim generic context conflict.

#### AG06 · P1 · Compositional rule transfer gap

**Hypothesis:** Quantization có thể giữ được từng primitive learned in-context nhưng mất khả năng ghép chúng trên held-out combinations.

**Test:** Symbolic lookup/transform episodes, hold out compositions; test individual rules and composed queries.

**Controls:** Dense, direct demonstration of composed rule, matched difficulty, oracle primitive calls.

**Metric / falsifier:** Excess composition gap ≥3 pp; dừng nếu explained by primitive error product.

**Prior registry / boundary:** K07,C10; Compositional generalization literature; PTQ-specific interaction needed.

### AH — Rate–distortion and coding

#### AH01 · P0 · Distortion–entropy antagonism

**Hypothesis:** Hai quantizers có cùng bpw và output distortion có thể khác nhiều về symbol entropy; entropy-aware fitting có thể khai thác khoảng trống.

**Test:** Sweep legal codebooks, optimize loss+lambda measured encoded length, evaluate held-out NLL and tile decode.

**Controls:** RTN, GPTQ, EntroLLM, fixed-bit packing, entropy coding post hoc.

**Metric / falsifier:** Actual bytes incl tables/offsets; Pareto gain ≥5% storage at NLL noninferiority; dừng nếu posthoc entropy matches.

**Prior registry / boundary:** G02,B10; EntroLLM, Shannon-bound compression; generic Huffman already done.

#### AH02 · P1 · Tile-local conditional entropy

**Hypothesis:** Conditional code entropy giữa hàng hoặc block liền kề có lợi cho storage nhưng random access boundaries hạn chế gain.

**Test:** Fit order-0 vs tile-local context code, vary tile size and offsets, measure exact compressed stream.

**Controls:** Static Huffman/rANS, zstd offline, uncompressed packing, matched decoder bandwidth.

**Metric / falsifier:** Effective bpw, random tile latency; dừng nếu index overhead erases gain.

**Prior registry / boundary:** G01,Q04; Approaching Shannon Bound with Lossless LLM Weight Compression; no generic context coding novelty.

#### AH03 · P1 · Shared codebook amortization threshold

**Hypothesis:** Codebook riêng cho module cải thiện distortion nhưng chi phí metadata phá lợi ích ở tensor nhỏ; threshold có thể dự báo.

**Test:** Fit shared and per-module VQ at same storage cap, vary tensor size and similarity; held-out tensors.

**Controls:** AQLM, QuIP#, QTIP, scalar, codebook-size matching.

**Metric / falsifier:** Predicted break-even error and true bytes; dừng nếu tensor size alone equal predictor.

**Prior registry / boundary:** B03,B10; AQLM/QTIP; codebook metadata tradeoff known, predictor conditional.

#### AH04 · P1 · Tail decoding cost matters

**Hypothesis:** Cùng mean compressed length nhưng variance theo tiles làm tăng decode stalls ở serving workloads.

**Test:** Measure p50/p95 tile lengths, decoder and GPU stall with matched mean actual bytes; static vs bounded-length coding.

**Controls:** Fixed packing, Huffman, rANS, equal tile shape/workload; no fake runtime.

**Metric / falsifier:** p95 latency ≥5% better at equal quality; dừng nếu bottleneck is GEMM not decoding.

**Prior registry / boundary:** G01,Z05; Entropy-coded inference, QTIP; hardware study required.

#### AH05 · P1 · Functional metric changes VQ codeword occupancy

**Hypothesis:** Downstream-weighted distortion shifts codebook occupancy, potentially reducing entropy or making it worse.

**Test:** Optimize same codebook size with Euclidean vs covariance vs projected metric; measure entropy and NLL on held-out.

**Controls:** AQLM, QTIP, CurveTQ; same training steps, same storage accounting.

**Metric / falsifier:** Joint rate-distortion frontier; dừng nếu projected loss no Pareto gain.

**Prior registry / boundary:** E10,H01; CurveTQ curvature weighting; not claiming curvature codebook itself.

#### AH06 · P2 · Progressive residual stream coding

**Hypothesis:** A base code plus selectively loaded refinement stream can provide useful multiple operating points without storing separate full models.

**Test:** Build base and optional residual code, count both resident and disk bytes, compare independent checkpoints and nested grid.

**Controls:** Q01, residual VQ/AQLM, independent W3/W4; same legal export and load cost.

**Metric / falsifier:** Quality-storage-latency frontier; dừng nếu no real operating point improves.

**Prior registry / boundary:** Q01,N07; Progressive coding and residual VQ established; conditional deployment question.

### AI — Multimodal functional alignment

#### AI01 · P0 · Cross-modal substitution asymmetry

**Hypothesis:** Quantization reduces causal response to image changes more than to equivalent text evidence, after matching dense effect.

**Test:** Paired minimal image edits and matched caption edits for factual visual tasks; 2x2 precision×intervention.

**Controls:** Dense, MBQ, VLM-PTQ, visual encoder dense, language-only and image-only.

**Metric / falsifier:** Difference-in-differences of correct-answer log odds ≥10% of dense response; dừng nếu dense difficulty explains.

**Prior registry / boundary:** AD01,AE03; VLM-PTQ, Grounding on Request; multimodal causal effect not generic modality sensitivity.

#### AI02 · P1 · Spatial relation vs object identity

**Hypothesis:** Quantization may damage relational binding more than recognition of constituent objects.

**Test:** Counterfactual synthetic scenes swap left/right or color-object bindings, measure isolated recognition and relation.

**Controls:** Dense, identical pixel perturbation controls, same resolution/token count, MBQ.

**Metric / falsifier:** Excess relational error after object accuracy matching; dừng if no reproducible interaction.

**Prior registry / boundary:** C10,AG06; ImpQuant, visual grounding benchmarks; relation-specific mechanism required.

#### AI03 · P1 · Bridge quantization bottleneck

**Hypothesis:** Quantizing visual projector can alter cross-modal alignment disproportionately to same storage spent in vision encoder or LM.

**Test:** Restore one component at a time under legal byte cap, compare response to paired image edits.

**Controls:** VLM-PTQ, MASQuant, MBQ; matching bytes, not number of layers.

**Metric / falsifier:** Counterfactual fidelity per byte and VQA accuracy; dừng if global allocation wins.

**Prior registry / boundary:** B09,F01; MCTQ, modality-aware PTQ; not generic component sensitivity.

#### AI04 · P1 · Resolution transfer of quantizer

**Hypothesis:** Calibration at one image resolution fails at another due to spatial token distribution, even matching total vision tokens.

**Test:** Calibrate at resolutions/tilings with same token count across prompts; held-out size and layouts.

**Controls:** MBQ, VLM-PTQ, mixed resolution calibration, random matched image crops.

**Metric / falsifier:** Worst-resolution excess error; dừng if diverse calibration resolves at same cost.

**Prior registry / boundary:** D07,V05; VLMQ, ImpQuant; resolution transfer distinct from token saliency.

#### AI05 · P1 · Distractor dilution under quantization

**Hypothesis:** Adding irrelevant image regions can amplify loss of target evidence under quantization beyond dense distractor sensitivity.

**Test:** Synthetic multi-object scenes with fixed target and graded distractors; paired image edits.

**Controls:** Dense, fixed resolution, text distractor controls, MBQ, attention masks for diagnosis.

**Metric / falsifier:** Interaction slope of accuracy vs distractors; dừng if vision token count alone predicts.

**Prior registry / boundary:** D05,H08; Visual overrepresentation VLMQ; causal distractor perturbation is target.

#### AI06 · P2 · Cross-modal counterfactual objective

**Hypothesis:** Preserving answer-logit response to image changes may improve grounding beyond ordinary multimodal reconstruction.

**Test:** Add paired contrast loss to standard PTQ on same calibration pair count; held-out object/relation families.

**Controls:** MBQ, VLM-PTQ, MCTQ, unpaired token-reweighted calibration.

**Metric / falsifier:** ≥2 pp counterfactual accuracy gain without >1 pp ordinary VQA degradation; dừng if control equal.

**Prior registry / boundary:** AE03,AI01; Grounding on Request, VLM-PTQ; method conditional on AI01.

### AJ — Intervention-preserving PTQ

#### AJ01 · P0 · Intervention Jacobian mismatch

**Hypothesis:** Dense and quantized models with similar unsteered outputs may differ in derivative of response to an activation intervention.

**Test:** Freeze dense steering vectors for benign sentiment/style tasks; symmetric finite differences at zero on shared prefixes.

**Controls:** Dense, GPTQ/AWQ, CAA, scalar dose retuning, quantized-derived vectors.

**Metric / falsifier:** Held-out normalized derivative error, response sign agreement; dừng if scalar retuning closes gap.

**Prior registry / boundary:** E10,AE01; Steering Under Compression; generic dose-response already investigated.

#### AJ02 · P0 · Non-collinear intervention transport

**Hypothesis:** Quantization alters steering direction, not just amplitude; best scalar cannot recover response across multiple target outputs.

**Test:** Measure vector of logit contrast derivatives for several concepts; fit scalar on cal, test residual on dev.

**Controls:** Scalar dose, orthogonal Procrustes with matched calibration, random directions, dense-dense seed control.

**Metric / falsifier:** Residual after optimal scalar >10% of dense response on 2 families; dừng if scalar enough.

**Prior registry / boundary:** AJ01,E03; Steering Under Compression, local linear optimal control; narrow transport question.

#### AJ03 · P1 · Commutator of precision and intervention

**Hypothesis:** Quantizing weights after learning an intervention can yield different response than relearning the intervention on quantized model.

**Test:** Cross 2x2 vector origin dense/quantized and execution dense/quantized; match sample count and norm.

**Controls:** Dense CAA, recalibration, random vector, no intervention; control activation coordinate alignment.

**Metric / falsifier:** Transfer gap in benign task utility; dừng if quantized relearning fully restores at negligible cost.

**Prior registry / boundary:** N04,T01; Steering under compression and steering transfer; no generic commutator novelty.

#### AJ04 · P1 · Intervention composition defect

**Hypothesis:** Quantization changes the nonadditive effect of two benign interventions beyond individual response errors.

**Test:** Factorial zero/A/B/A+B on shared prompts for style and sentiment, fixed dose; measure logit contrasts.

**Controls:** Dense, random direction pairs with same cosine, same layer, single intervention controls.

**Metric / falsifier:** Excess interaction contrast CI; dừng if additive model adequate after calibration.

**Prior registry / boundary:** A10,AJ01; Activation steering composition literature; precision-specific cross effect.

#### AJ05 · P1 · Intervention location stability

**Hypothesis:** Optimal layer for steering may shift under quantization even if representation similarity remains high.

**Test:** Layer sweep fixed target and dose grid, evaluate train/dev; compare best dense layer to quantized choice.

**Controls:** Dense CAA, retuned dose, layer-matched random vectors, search-budget parity.

**Metric / falsifier:** Transfer regret of frozen layer ≥10%; dừng if layer order stable or dose explains.

**Prior registry / boundary:** T04,AE06; Steering placement and control already studied; conditional layer transfer.

#### AJ06 · P1 · Response-preserving PTQ

**Hypothesis:** A contrastive finite-difference objective preserves both ordinary predictions and benign intervention response better than ordinary block loss.

**Test:** Joint PTQ on clean and ±epsilon activation pairs, freeze interventions, held-out direction family and prompts.

**Controls:** GPTQ, AWQ, OmniQuant, same-token augmented calibration, scalar retune.

**Metric / falsifier:** ≥10% response-error reduction at equal bytes and no NLL increase >0.005; dừng if simple retune matches.

**Prior registry / boundary:** AJ01,AJ02; Steering Under Compression, local linear control; require algorithmic contribution.

### AK — Diffusion conditional dynamics

#### AK01 · P1 · Classifier-free guidance residual correlation

**Hypothesis:** Quantization residuals of conditional and unconditional diffusion branches can cancel or amplify after guidance; cross covariance predicts which guidance strengths fail.

**Test:** Same latent/timestep/noise, vary guidance scale, quantize only cond/uncond in diagnostic and both in deployment.

**Controls:** SVDQuant, Q-Diffusion, Q-Drift, dense guidance sweep, matched branch error.

**Metric / falsifier:** Held-out guided residual prediction and CLIP/FID; dừng if independent variance predicts equally.

**Prior registry / boundary:** A01,F09; Q-Drift, diffusion error propagation; CFG branch contrast must be new beyond known correction.

#### AK02 · P1 · Conditional direction preservation

**Hypothesis:** Quantization can preserve unconditional denoising but distort the direction representing prompt semantics.

**Test:** Measure cosine and norm of conditional-minus-unconditional scores on paired prompts, shared latent.

**Controls:** Dense, SVDQuant, Q-Sched, timestep reconstruction, fixed guidance.

**Metric / falsifier:** Prompt contrast alignment and paired attribute correctness; dừng if magnitude correction enough.

**Prior registry / boundary:** AK01,AE03; Q-Sched, deformable scheduler; not generic timestep correction.

#### AK03 · P1 · Spatial frequency-dependent trajectory error

**Hypothesis:** Low-frequency and high-frequency residual errors with same energy have different final semantic and texture costs.

**Test:** Band-limit matched norm residual at fixed timestep; compare to real quantization residuals across steps.

**Controls:** Dense matched perturbation, SVDQuant, Q-Drift, same seeds/sampler.

**Metric / falsifier:** Frequency-conditioned final LPIPS and semantic accuracy; dừng if norm/time explains effect.

**Prior registry / boundary:** E01,F07; Diffusion error propagation; frequency-specific causal intervention narrower.

#### AK04 · P2 · Solver-order vs quantization error crossover

**Hypothesis:** Increasing solver order at fixed function evaluations can fail if quantization noise dominates truncation error.

**Test:** Compare legal samplers with same NFE, fixed checkpoint, shared initial latents, multiple precisions.

**Controls:** Q-Sched, Sampling-Aware Quantization, Q-Drift, dense solver order controls.

**Metric / falsifier:** Pareto NFE-quality with held-out prompt distribution; dừng if existing sampling-aware method matches.

**Prior registry / boundary:** G07,Y04; Sampling-Aware Quantization already studies solver order; extension only, high overlap.

#### AK05 · P1 · Conditional residual covariance shift across guidance

**Hypothesis:** A correction learned at one guidance scale may not transfer when conditional/unconditional residual covariance changes with latent trajectories.

**Test:** Fit correction on fixed scale, transfer to held-out scales and prompts; separate shared latent from free-running.

**Controls:** Q-Drift, deformable scheduler, per-scale calibration upper bound; same calibration budget.

**Metric / falsifier:** Transfer regret of correction; dừng if universal correction works.

**Prior registry / boundary:** AK01,Q06; Q-Drift and deformable scheduler; generalization test not generic correction.

#### AK06 · P2 · Joint guided-score PTQ

**Hypothesis:** Direct preservation of conditional-minus-unconditional score may protect prompt adherence better than ordinary denoiser reconstruction.

**Test:** Fit legal PTQ with same number of paired branch calls; held-out guidance and prompt attributes.

**Controls:** SVDQuant, Q-Diffusion, Q-Sched, Q-Drift, standard paired branch reconstruction.

**Metric / falsifier:** ≥2 pp attribute accuracy at noninferior FID and same compute; dừng if schedule correction equal.

**Prior registry / boundary:** AK01,AK02; Diffusion PTQ and guidance-aware work; scope amendment required.

## 7. Source audit (partial)
- R601 — [Why Does Post-Training Quantization Work?](https://arxiv.org/abs/2609.11716). Abstract; error cancellation already studied. AF must isolate multiplication and exceed block controls.
- R602 — [Activation Denoising](https://www.microsoft.com/en-us/research/publication/activation-denoising-a-robustness-view-on-parallel-vs-sequential-llm-quantization/). Project abstract; sequential/parallel error compensation not new.
- R603 — [FPTQuant](https://proceedings.mlr.press/v306/van-breugel26a.html). Proceedings abstract; dynamic scaling and function-preserving transforms occupied.
- R604 — [cuDNN SwiGLU FP4 Gate / Up Product](https://docs.nvidia.com/cudnn/latest/operations/Matmul/gemm_fusions/swiglu_fp4_decode). Documentation excerpt; fused FP4 product already exists; hardware availability unverified.
- R605 — [Where to show Demos in Your Prompt](https://aclanthology.org/2025.emnlp-main.1503/). Proceedings abstract; positional bias of ICL known; AG must control position.
- R606 — [Addressing Order Sensitivity of In-Context Demonstration Examples](https://aclanthology.org/2024.findings-acl.386/). Proceedings abstract; demo-order effect not novel.
- R607 — [QTIP](https://papers.nips.cc/paper/2024/hash/6de2e84b8da47bb2eb5e2ac96c63d2b0-Abstract-Conference.html). Proceedings abstract; trellis coding is established.
- R608 — [QTIP repository](https://github.com/Cornell-RelaxML/qtip/blob/main/README.md). README excerpt; no source audit or run.
- R609 — [CurveTQ](https://arxiv.org/abs/2610.09212). Abstract; curvature-weighted trellis search occupied.
- R610 — [EntroLLM](https://arnabsanyal.com/icassp2026/entrollm.html). Author project excerpt; lossless Huffman compression of quantized weights occupied.
- R611 — [Approaching Shannon Bound with Lossless LLM Weight Compression](https://arxiv.org/abs/2606.15789). Search excerpt via mirror; primary page not independently opened; random-access coding adjacent.
- R612 — [VLM-PTQ](https://openaccess.thecvf.com/content/CVPR2026/html/Deng_VLM-PTQ_Efficient_Post-Training_Quantization_for_Large_Vision-Language_Models_CVPR_2026_paper.html). Proceedings abstract; modality-aware channel importance and calibration occupied.
- R613 — [VEQ](https://proceedings.mlr.press/v306/qin26d.html). Proceedings abstract; modality-aware MoE calibration occupied.
- R614 — [MCTQ](https://aclanthology.org/2026.emnlp-main.1997/). Proceedings excerpt; modality gradient conflict addressed.
- R615 — [ImpQuant](https://proceedings.mlr.press/v306/zhou26c.html). Proceedings abstract; token importance weighting occupied.
- R616 — [Grounding on Request](https://arxiv.org/abs/2610.33841). Abstract; conflict-preserving counterfactual modality interventions known.
- R617 — [Steering Under Compression](https://arxiv.org/abs/2609.06473). Search excerpt via alphaXiv; dose-response and capability tradeoff already studied; primary not fully reviewed.
- R618 — [Local Linearity of LLMs Enables Activation Steering](https://proceedings.mlr.press/v306/skifstad26a.html). Proceedings excerpt; optimal control and local linearity occupied.
- R619 — [Q-Sched](https://proceedings.mlr.press/v306/frumkin26a.html). Proceedings abstract; sampler adaptation occupied.
- R620 — [Absorbing Quantization Error by Deformable Noise Scheduler](https://proceedings.mlr.press/v306/yang26aa.html). Proceedings abstract; marginal preservation and deterministic/stochastic correction occupied.
- R621 — [Error Propagation Mechanisms and Compensation Strategies for Quantized Diffusion Models](https://proceedings.mlr.press/v306/liu26fv.html). Proceedings abstract; cumulative error compensation occupied.
- R622 — [Q-Drift](https://arxiv.org/abs/2603.18095). Abstract; sampler drift correction occupied.
- R623 — [Sampling-Aware Quantization for Diffusion Models](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_Sampling-Aware_Quantization_for_Diffusion_Models_CVPR_2026_paper.html). Search excerpts of paper; method-level audit pending; solver-aware quantization occupied.

## 8. Gate
Step5 BLOCKED. CPU synthetic diagnosis only. No LLM conclusion, no new confirmed novelty, no Step6. Next: verify GPU access, pin checkpoints/splits/baselines, run original cheap falsification. If user approves scope amendment, AF/AG/AJ screened only when controls can run.
