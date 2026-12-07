# Bước 2 — Deep Technical Review

Ngày chốt: 05/12/2026 | Quantization AI | V5 | Gate CONDITIONAL

## 1. Phạm vi và việc đã thực hiện

Thực thi theo contract V3 và shortlist V4; lập hồ sơ 30 paper và 12 repo. 29 paper có HTML truy cập được, đối chiếu các đoạn và mục chọn lọc; 1 paper chỉ abstract (P043). Không đánh đồng HTML truy cập được với đọc trọn vẹn mọi đoạn, appendix và proof. 12 repo được kiểm tra README/cây thư mục hoặc trang file; không clone/pin/test. Nguồn trực tiếp và vị trí chứng cứ nằm trong từng hồ sơ. Toàn bộ kết quả số là của tác giả, không phải thực nghiệm của nhóm.

## 2. Kết luận kỹ thuật liên ngành

A: local reconstruction, asymmetric compensation, attention-aware curvature, robust objective, function-preserving transform và tangent interaction đều có đối thủ gần. Điểm đặc biệt là tương tác tangent không luôn cải thiện ranking (P041); exact isolated vectors là control bắt buộc. Không thể chỉ thêm JVP hoặc cross-layer term rồi gọi là đóng góp mới.

C: RSQ đã dùng token importance; FAIR-Calib dùng frontier/margin trong diffusion; OnQ phục hồi reasoning từ student trajectory; LAQuant dùng lookahead và calibration alignment. Cần phân biệt preservation của local logits với hậu quả task-level, nhưng chưa xác nhận đây là gap mới. Token inflation đã được P048 báo cáo, phải tính time-to-solution.

B: STEPQuant, LoReS, LRB/BDR, decay-aware allocation và joint KV/state đã phủ phần lớn cơ chế V3. Hướng này vẫn có thể có phát hiện khoa học, nhưng không ưu tiên thử nghiệm chỉ bằng cách ghép các thành phần có sẵn.

D: CHALICE và curvature replay cho thấy tối ưu code/scale theo format hợp lệ đã được nghiên cứu. P043 chỉ abstract, cần bổ sung full text. Không so sánh INT4 với FP4 nếu thiếu chi phí metadata, packing và backend.

## 3. Khung phân tích toán học chung (tổng hợp của dự án)

Với Y=WX, E=Q(W)-W, local reconstruction là ||EX||²_F=tr(E XXᵀ Eᵀ). Đây không phải loss đầu cuối. Nếu input sau các lớp trước đã lượng tử hóa là Xq, residual đúng là Q(W)Xq-WX = E X + Q(W)(Xq-X). Công thức đại số này giải thích tại sao local loss có thể bỏ sót upstream mismatch; Qronos/TurboBoA đã xử lý một phần, không phải theorem mới.

Ở cấp logit, g_l=J_l vec(E_l); tổng bình phương gồm năng lượng riêng và các tích chéo. Remainder phi tuyến và phân phối prefix thay đổi không được đảm bảo nhỏ. So sánh additive, tangent interaction, exact isolated-vector và joint perturbation ở cùng chi phí profiling.

Ở cấp recurrent state, với transition cố định A_t và sai số ghi e_t, delta_t=A_t delta_(t-1)+e_t. Khi A_t phụ thuộc vào state hoặc prefix khác nhau thì công thức cần thêm residual. Sai số cross-time có thể cộng hoặc triệt; LoReS đã dùng stochastic rounding để kiểm tra cơ chế này. Không khẳng định independence vô điều kiện.

Ở cấp deployment, thời gian hoàn thành nhiệm vụ gần đúng gồm prefill + tổng decode latency + overhead. Token count thay đổi khiến throughput không đủ đại diện. Báo cáo task success, length, truncation, bytes và latency thực tế.

## 4. So sánh và quyết định tạm thời

Không có phương pháp chung chiến thắng mọi nhóm tensor/bitwidth. Ưu tiên đọc và kiểm tra thêm A/C: P041, P013, P040, P014, P047, P048, P044. B chỉ nếu có câu hỏi độc lập rõ; D làm ràng buộc triển khai. Đây là ưu tiên audit, không chọn main candidate và không lập danh sách 15–25 gap (thuộc Bước 3).

Những ý tưởng không được coi là độc lập mới: local robust penalty; asymmetric correction; function-space sensitivity; pairwise cross-layer cost; token-importance weighting; on-policy distillation; decay-aware state allocation; joint KV/state budget; legal FP4 code-scale coupling. Cần novelty audit chính thức trước khi phát triển.

## 5. Baseline admission và kiểm soát

Tầng 1: BF16, RTN, GPTQ, AWQ (W-only), QuaRot (W/A), chọn checkpoint nhỏ đã hỗ trợ. Tầng 2: WUSH/CAT/FPTQuant cho transform, Qronos/BoA/TurboBoA/DRQ cho reconstruction, RSQ/LAQuant/OnQ cho calibration hoặc QAT; không so PTQ và QAT nếu không báo chi phí. Tầng 3: STEPQuant, LoReS, LRB/BDR, KIVI và joint KV/state nếu hướng B được chọn; native FP4 nếu có GPU/backend hợp lệ.

Mỗi pilot cần cùng model revision, group size, format, target tensors, calibration tokens, effective bytes, seed, quantization time và evaluation budget. Đối với QAT: thêm số teacher calls, rollout tokens, train steps và GPU-hours. Đối với state: cùng writeback interval và residual buffer. Đối với reasoning: paired prompts, stop rules, max tokens, truncation, task success. Không dùng bảng tác giả như leaderboard liên phương pháp.

Các repo ưu tiên engineering: FastForward để can thiệp quantizer, GPTQ/AWQ để làm chuẩn, TorchAO/LLM Compressor để xuất và đo triển khai. FPTQuant có preset 1B; WUSH có recipe 3B; TurboBoA có OPT-125m. STEPQuant ví dụ TP4 không được giả định chạy trên 4 account độc lập. Chưa cấp quyền hoặc chạy job.

## 6. Tài nguyên và gate

GPU-hours thực tế: 0. Quota kế hoạch 2.700h/21 ngày, dự phòng 540h; chưa xác minh. Không thay đổi ngân sách V3. Repo clone bị chặn DNS. Không có kết quả benchmark mới. Step 1 vẫn CONDITIONAL. Step 2: CONDITIONAL, vì chưa kiểm toán đầy đủ paper/appendix, code/commit/license, chưa chạy smoke test. Không đánh dấu completed_steps. Dừng ở Bước 2; Bước 3 chỉ theo lệnh người dùng.

## 7. Hồ sơ đầu ra

02_Deep_Technical_Review.pdf và .md; paper_reviews/ (30); repository_reviews/ (12); method_comparison.xlsx/CSV; repository_comparison.csv; technical_findings.csv; limitations.md; raw_evidence/access_log.md; updated state/manifest/README/prompt. Workbook là bảng tra cứu, không phải xếp hạng hiệu năng.

## 8. Danh mục chứng cứ kỹ thuật theo paper

### P041 — Where Compression Hurts: Function-Space Sensitivity for Mixed-Precision Neural Network Quantization

JVP per layer/action, additive and vector composition. g=J_l vec(Q(W_l)-W_l); score=mean ‖sum g‖²; compare direct isolated vectors

Chứng cứ: KL Spearman MobileNetV3-S 0.705→0.776, direct-vector 0.847; DeiT-Tiny 0.946→0.921 with interaction. (§3, §5.2–5.4, appendix F–K).

Giới hạn: CNN and DeiT, not LLM; finite perturbation remainder grows at low bits; no pinned code.

Đối chứng đề xuất: Compare scalar JVP, vector JVP, exact isolated delta, joint exact delta at equal profiling budget; assess held-out rank and calibration shift.

Nguồn: https://arxiv.org/html/2612.03270

### P013 — When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization

Distributionally robust code refinement (DRQ). E=Q-W; H=XXᵀ/n; C=(1-β)H+βI; minimize tr(EHEᵀ)+α‖EC^(-1/2)‖₂². Rank integer moves using dominant generalized direction; accept only robust improvement.

Chứng cứ: Authors use separate checking subsets to limit reconstruction degradation, preserve scales and zero points. No inference operator change. (§3.3 algorithm, App B.8, C–E).

Giới hạn: Worst direction is local and may be unrealistic; α,β, search budget matter; code availability unverified.

Đối chứng đề xuất: Compare fixed-grid GPTQ vs DRQ with same calibration and extra refinement budget; evaluate held-out tasks and directional loss.

Nguồn: https://arxiv.org/html/2610.11226

### P046 — Audit at the Precision You Deploy: Quantization Reshapes a Subliminally Learned Preference

Matched-norm error interventions and behavior audit. Net preference R=(p_student-p_control)/(p_student16-p_control16); shuffle, negate or replace rounding residual.

Chứng cứ: Seed 42: HQQ4 R=1.30, NF4 R=0.30; both quantizers preserve most fine-tuning delta. (§III-E, Table II–III).

Giới hạn: One installed preference, one family, two seeds; shuffled error not a legal quantized artifact.

Đối chứng đề xuất: Use matched norm perturbation as mechanistic control, separately evaluate legal codes; paired behavioral outcomes.

Nguồn: https://arxiv.org/html/2611.00665

### P010 — TWLA: Achieving Ternary Weights and Low-Bit Activations for LLMs via Post-Training Quantization

E2M-ATQ, Kronecker rotation, ILA-AMP. Ternary codebook relocation; tri-modal Gaussian surrogate on transformed rows; adjacent layer pair cost in bit allocation.

Chứng cứ: Table excerpt reports W1.58 A4MP, not uniform W1.58A4; must count precision mix. (§3.2–3.4, §4, App A–B).

Giới hạn: Scope is ternary and activation allocation; search complexity and actual effective bits need audit.

Đối chứng đề xuất: Compare pairwise adjacent cost vs independent allocation at same activation and kernel constraints; ablate rotation.

Nguồn: https://arxiv.org/html/2606.13054

### P002 — Dissecting Quantization Error: A Concentration-Alignment Perspective

Concentration–Alignment Transforms (CAT). SQNR separates concentration and alignment; common orthogonal rotation leaves alignment invariant, unlike nonorthogonal transforms.

Chứng cứ: Authors report CAT competitive with transform baselines; §3 reports rotation improves activation concentration by >10 dB on selected down_proj. (§2–4, §6, Appendix A).

Giới hạn: Local statistical model; calibration covariance, transform overhead, nonuniform formats and end-task implications not guaranteed.

Đối chứng đề xuất: Compare Hadamard, CAT, WUSH on shared groups and quantizer; audit alignment separately from concentration.

Nguồn: https://arxiv.org/html/2603.04359

### P001 — FPTQuant: Function-Preserving Transforms for LLM Quantization

FPTQuant merges Q/K and V transforms plus pseudodynamic residual scaling. Use transformer invariances to reshape activations, initialize transforms locally then end-to-end distill; exact FP function before quantization is prerequisite.

Chứng cứ: Proceedings reports up to 3.9× speedup over FP, specific setup only; Fig 2 shows selected kurtosis 2278→544. (§3, §4; ICML abstract; R001).

Giới hạn: Architecture-specific equivariances; need verify numerical invariance, fusion and backend; older abstract differs from proceedings.

Đối chứng đề xuất: Use official preset, compare FP outputs before quantization and same static W4A4 after; count train and online overhead.

Nguồn: https://arxiv.org/html/2506.04985

### P007 — WUSH: Near-Optimal Adaptive Transforms for LLM Quantization

WUSH data-aware blockwise nonorthogonal transform. Damped weight and activation second moments; Cholesky then SVD of W'ᵀX'; Hadamard times inverse square root singular spectrum and factors.

Chứng cứ: Authors report MXFP4 Llama3.1-8B-Instruct +2.8 average points RTN and +0.7 GPTQ against Hadamard; up to 5.8× layer throughput vs BF16. (Alg 1–2; §4–6; ICML abstract).

Giới hạn: Near-optimality under quantization model assumptions, not universal real-task optimality; per-layer throughput not end-to-end.

Đối chứng đề xuất: Hold group format and calibration fixed; compare WUSH with CAT and Hadamard; measure condition number and transformation cost.

Nguồn: https://arxiv.org/html/2512.00956

### P037 — BoA: Attention-aware Post-training Quantization without Backpropagation

BoA attention-level reconstruction with Kronecker Hessian. H≈H_col⊗H_row; Cholesky factors; GPTQ quantize rows and compensate remaining output rows.

Chứng cứ: Repo reports Qwen3-4B INT3 Wiki2 PPL 28.19; not comparable outside same recipe. (§3.2–3.3, Alg 1, App B–C; R020).

Giới hạn: Approximate separability/attention scope; row ordering and block_v affect quality and memory.

Đối chứng đề xuất: Contrast layer output reconstruction vs attention output reconstruction with shared grid and fixed order tuning budget.

Nguồn: https://arxiv.org/html/2406.13474

### P038 — TurboBoA: Faster and Exact Attention-aware Quantization without Backpropagation

TurboBoA joint row quantization, asymmetric error compensation, scale refinement. Use H_in,H_out and R=α(X-Xq)Xᵀ; quantize N output channels together, propagate errors and refine grid by coordinate descent.

Chứng cứ: README evaluates four row/column ordering combinations, reports best; tuning budget must be matched. (§3, Algorithm 1, App C–E; R018).

Giới hạn: Exactness pertains to stated approximation/update, not full nonlinear model; potential tuning selection bias.

Đối chứng đề xuất: Use BoA and GPTQ/Qronos controls, count search over orderings; compare output reconstruction and runtime.

Nguồn: https://arxiv.org/html/2602.04929

### P039 — Qronos: Correcting the Past by Shaping the Future... in Post-Training Quantization

Qronos asymmetric reconstruction and error diffusion. Minimize ‖Xw-Xq q‖² in source column convention, alternating correction and diffusion as code coordinates are fixed.

Chứng cứ: §3.2 shows OPTQ biased under input mismatch; paper reports lower block error. No independent reproduction. (§3.1–3.2; App A,D,F–H).

Giới hạn: Local linear target; conditioning and transform/grid dependence; need author-code pin.

Đối chứng đề xuất: Compare symmetric and asymmetric reconstruction, equal HIP/grid and calibration; perturb upstream activations separately.

Nguồn: https://arxiv.org/html/2505.11695

### P040 — LAQuant: A Simple Overhead-free Large Reasoning Model Quantization by Layer-wise Lookahead Loss

LAQuant one-layer lookahead QAT. SmoothL1(F_(l+1)(Q_l(hq)), F_(l+1)(F_l(hfp))); calibration subspace alignment.

Chứng cứ: W3 Qwen3-4B AIME25 +1.93 pp over matched ParoQuant++; authors report 3.42× decoding vs FP16 RTX A6000; k=2 adds cost without gain in ablation. (§4.1–4.4, §5, App B–I).

Giới hạn: Training budget and reasoning-domain corpus matter; blind-review code link not verified; not cache quantizer.

Đối chứng đề xuất: Compare k=0/1/2 under equal train tokens and GPU time, same task split; include matched GPTQ and QAT.

Nguồn: https://arxiv.org/html/2605.08755

### P044 — Beyond Bitwidth: Deployment-Constrained Mixed-Precision Quantization for Multilingual LLM Inference on NVIDIA Blackwell

Deployment-constrained empirical selection. Require packed execution, actual memory, quality and latency; test restoration effects and held-out selection.

Chứng cứ: Korean vs reasoning rankings Spearman -0.046 to 0.256; dev winner failed final; W2 native execution still degenerates. (§3, §5.4–5.8, §7).

Giới hạn: One model/GPU; independent INT8 allocation effect unidentified; not new kernel.

Đối chứng đề xuất: Use separate dev/final sets and factorial precision/activation tests; compare predicted versus measured mixed configuration.

Nguồn: https://arxiv.org/html/2611.21974

### P008 — Preserve-Then-Quantize: Balancing Rank Budgets for Quantization Error Reconstruction in LLMs

Structured Residual Reconstruction (SRR). Split rank r into k preserved leading scaled directions and r-k residual-error SVD; L²(k)=‖SE_k‖²_F times unrecoverable spectral fraction.

Chứng cứ: Authors compare PTQ and QPEFT; exact rank scan expensive because each k requires quantization/SVD. (§4.1–4.3, Eq 3, §5–6).

Giới hạn: Residual factors add bytes and compute; rank proxy may not transfer across quantizers.

Đối chứng đề xuất: Same total rank and actual bytes, k=0/r and optimized split; test transfer of rank choice.

Nguồn: https://arxiv.org/html/2602.02001

### P023 — GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers

GPTQ local second-order PTQ. Min ‖(W-Q)X‖²_F; damp H=XXᵀ, Cholesky inverse; greedy code and lazy error compensation to remaining columns.

Chứng cứ: Repo LLaMA-7B Wiki2 4-bit RTN 6.29 vs GPTQ 6.09, BF16/FP16 reference 5.68 in that table. (§3–4, Algorithm 1, §5; R023).

Giới hạn: Approx local reconstruction; old dependencies and kernels; group size/act-order important.

Đối chứng đề xuất: Use RTN vs GPTQ with same grid, token subset and group size; log damping and order.

Nguồn: https://arxiv.org/html/2210.17323

### P024 — AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration

AWQ activation-aware scaling. Rescale weight channels and inversely scale activations to preserve FP function; choose scales via calibration output error.

Chứng cứ: Paper tests activation saliency and edge serving; README includes efficient W4A16 CUDA kernels. (§3.1–3.2, Eq 1–2, §4–5; R024).

Giới hạn: Scale folding only if compatible graph; weight-only versus W/A comparison unfair; check clipping and actual pack.

Đối chứng đề xuất: Use same group scale and calibration; compare AWQ scaling to no scaling and GPTQ.

Nguồn: https://arxiv.org/html/2306.00978

### P014 — Right On Q: Recovering Reasoning under Quantization via Self-Generated Trajectories

OnQ on-policy dynamic KL distillation. Teacher/student on student prefix; candidate-wise mixture of forward/reverse KL, stop-grad α=p/(p+q); length schedule.

Chứng cứ: Qwen3-4B W3 average 76.29 vs ReasoningQAT 74.22, full precision 79.93 (same paper table). (v2 §3.2 Eq 3, §5, App A–E).

Giới hạn: Additional rollout and training cost; not PTQ; decoding budgets and task distribution matter.

Đối chứng đề xuất: Fixed-response and on-policy with same teacher calls, tokens and train steps; compare KL variants and failure types.

Nguồn: https://arxiv.org/html/2610.29378

### P047 — RSQ: Learning from Important Tokens Leads to Better Quantized LLMs

RSQ rotation + token weighting + expansion. Weight activation columns by importance before reconstruction Hessian; AttnCon selected; shifted calibration sequences redistribute salient positions.

Chứng cứ: Expansion M=8; authors find position bias and stronger scaling after rotation. (§4.2–4.4, §5, App C–D; R021).

Giới hạn: Attention importance not necessarily causal; expansion increases cost; equal unique/processed tokens distinction.

Đối chứng đề xuất: Uniform vs AttnCon vs margin/entropy at equal token budget and rotation; evaluate long and short tasks separately.

Nguồn: https://arxiv.org/html/2503.01820

### P049 — FAIR-Calib: Frontier-Aware Instability-Reweighted Calibration for Post-Training Quantization of Diffusion Large Language Models

FAIR-Calib commit-frontier and fragility weighting. Teacher masked rollout, accumulate frontier-hit and sharpness terms across time; transfer static position weights to hidden MSE.

Chứng cứ: Theoretical bridge depends on commit policy and smoothness; diagnostics include post-commit mismatch and decision margin. (§3.3 Eq 9; §4; App B,D).

Giới hạn: Masked diffusion with irreversible commits is not autoregressive decoding; off-policy surrogate may fail on changed policy.

Đối chứng đề xuất: Only use diffusion if track requires; matched teacher probes, uniform and margin baselines; separate policy-specific claim.

Nguồn: https://arxiv.org/html/2606.06547

### P048 — Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models

Token inflation measurement and mitigation. Measure relative generated reasoning token count (CTIR) and answer accuracy; compare prompts, calibration and QAT.

Chứng cứ: Qwen3-4B INT4 CTIR avg RTN +42.5%, GPTQ +12.0%, AWQ +8.2%, HQQ +6.0%, ParoQuant +4.7%. (§4–7, Appendix B–D).

Giới hạn: Lengths depend on sampling, stop rules and truncation; not all token increases harmful; task distribution.

Đối chứng đề xuất: Pair prompts/seeds, record truncation, correctness, length, actual time to answer; do not optimize shorter at expense of success.

Nguồn: https://arxiv.org/html/2606.25519

### P004 — Low-Rank Quantization-Aware Training for LLMs

LR-QAT low-rank updates inside quantizer. Learn low-rank A B on downcast scaled weights before round/clip, then merge integer codes; gradient checkpointing.

Chứng cứ: Rank 32 ≈1.2% params on LLaMA-7B; rank 1 can induce high-rank integer perturbation; integer downcast fails W3 in ablation. (§3, §4.1–4.2, App B).

Giới hạn: Training cost, STE behavior and initial fractional information; not LoRA at inference.

Đối chứng đề xuất: Compare rank and initialization at matched trained parameter/time budget; check no extra inference branch.

Nguồn: https://arxiv.org/html/2406.06385

### P017 — Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs

Joint store-time fake quant, error feedback and allocation. Quantize on cache writes; use dequantized value on subsequent reads, test factorial KV/state grid and additivity.

Chứng cứ: Authors report KV4/S8+EF near zero ΔNLL on Qwen3.5-4B; joint cell not measured on GSM8K. 256 decode tokens main, 1024 selected. (§4, §6–8).

Giới hạn: Fake quant no speed proof; one GDN family plus Mamba control; single reasoning seed/subset.

Đối chứng đề xuất: Match bytes incl feedback buffer; KV-only, state-only and joint cells; test long decode and retrieval/reasoning separately.

Nguồn: https://arxiv.org/html/2611.38968

### P021 — Preserving Updates in Low-Bit Recurrent State Quantization

Low-rank bypass LRB and bounded directional rounding BDR. Retain small accumulated updates in rank-k bypass; merge residual into quantized state; bound direction reversals.

Chứng cứ: Bypass uses randomized SVD; retains at most (k+m)(d_k+d_v) elements in factor storage. (§2–3 Eq 7, §4, App A).

Giới hạn: Approximate mask and rank truncation; storage/compute overhead; potential rare update degradation.

Đối chứng đề xuất: Compare RTN, EF, SR, LRB, BDR with actual bytes and update-direction metrics.

Nguồn: https://arxiv.org/html/2610.15709

### P015 — Quantizing Recurrent Language Models Is Easier Than You Think

LoReS grouping, decay precision, rounding, rotation and format. Analyze recurrent cross-time error; stochastic rounding cancels cross terms in expectation under assumptions, not necessarily smaller fresh error.

Chứng cứ: Qwen3.5 INT6 ΔCE 0.0039 RTN vs 0.0016 SR; Mamba2 0.0270 vs 0.0352 in mixer zoo. (§4.1–4.5, Table 6, App C,E–H).

Giới hạn: SR not universal; seed variance and decay distribution; kernel throughput distinct from model throughput.

Đối chứng đề xuất: Same bytes and state update frequency; compare SR vs RTN with paired seeds and temporal covariance.

Nguồn: https://arxiv.org/html/2611.01864

### P020 — STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization

STEPQuant lifetime bit allocation and row-aware dual-axis fitting. Retention governs error persistence; fit state as r_i c_j z_ij, weighted by readout impact; SGLang kernel.

Chứng cứ: Reported cross-row contribution ≤3.1% at H=1024 under method; row/column RMS contrast 10.3×/19.4×. (§3–4, Eq 11, App A,C, R017).

Giới hạn: Cross-row omission may fail other settings; calibration transfer and architecture-specific kernel; README example TP4.

Đối chứng đề xuất: Hold effective bytes, retention, readout and writeback; compare row-aware and lifetime ablations, audit long generation.

Nguồn: https://arxiv.org/html/2609.38169

### P019 — Low-Bit Recurrent States in Hybrid Language Models

Decay-aware bit allocation from observability. Use observability Gramian distortion weights and normalized state ranges; log-quantize decay rates.

Chứng cứ: Authors report 3.3–27.9× lower excess NLL at mean 4-bit payload vs best of 7 baselines; gains shrink for less frequent writes. (§2–5, Table 1).

Giới hạn: Payload not total bytes; decay approximation and writeback frequency; submitted, not peer reviewed.

Đối chứng đề xuất: Compare equal total memory including metadata at C=1/16/64; ablate decay weighting and range.

Nguồn: https://arxiv.org/html/2609.30950

### P031 — KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache

KIVI asymmetric axes and recent FP residual. Key cache per-channel, value per-token; group old cache and retain recent full precision window; fused dequant/matmul.

Chứng cứ: Paper notes recent FP window crucial for GSM8K; CUDA/Triton support described. (§3.2–3.3, §4, App A).

Giới hạn: KV-only, not recurrent; residual memory varies with context; GQA/backend compatibility.

Đối chứng đề xuất: Same residual window, group sizes and effective bytes; compare uniform K/V axes and KIVI.

Nguồn: https://arxiv.org/html/2402.02750

### P042 — CHALICE: Hardware-Legal Code and Scale Optimization for FP4 Quantization

CHALICE joint codes and scales. Profile global multiplier, propose native code/scale moves, re-solve multiplier, verify whole-row objective before acceptance.

Chứng cứ: Tests Llama3.1-8B, Qwen3.5-9B/35B and Flash-Next; WikiText train 1024–4096 tokens; compares legal RTN/GPTQ/SOAR. (§3, §4, App B–E).

Giới hạn: Objective exactness local to specified verifier; no guarantee of task optimality; code export/runtime not independently verified.

Đối chứng đề xuất: Same legal scale lattice, calibration and search budget; test coupled versus independent moves and packed parity.

Nguồn: https://arxiv.org/html/2612.04850

### P043 — MXFP4 for LLM Inference: Complementary Post-Training Quantization Techniques and Their Interactions

Factorial study of rotation, PTQ and scale strategy. Only abstract available in this review; exact objective and factorial levels unresolved.

Chứng cứ: Authors report format-specific recipes across six LLMs; no numerical table inspected. (Abstract, submitted 24 Nov 2026).

Giới hạn: HTML inaccessible; full PDF and appendix not reviewed. No claims of exact algorithm.

Đối chứng đề xuất: Acquire full text and reproduce factorial with identical format constraints before interpreting effects.

Nguồn: https://arxiv.org/abs/2611.32873

### P045 — Replay the Curvature: Accurate and Scalable NVFP4 Quantization for Large Language Model Inference

Conditional metric and recurrence-exact scale replay. For fixed code Q and Schur metric S_G, s*=QᵀS_Gw/(QᵀS_GQ); three fixed-point proposals then replay GPTQ on exportable grid.

Chứng cứ: Authors explicitly distinguish marginal proposal score from final discrete layer objective; framework includes streaming export. (§4.1.2–4.1.4 Eq 10–11, App C,D).

Giới hạn: Scale replay depends on conditional metric, grid and candidate budget; large model infrastructure unverified.

Đối chứng đề xuất: Compare RTN/GPTQ versus conditional proposal and exact replay at same grid/search cost; verify export reload.

Nguồn: https://arxiv.org/html/2609.36654

### P027 — QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs

QuaRot: randomized Hadamard rotations and computational invariance. For row activations X and orthogonal R, XR and RᵀW preserve XW; absorb norm scaling into weights; fuse rotations where possible, apply online FFN and attention transforms; GPTQ weights, RTN activations.

Chứng cứ: Authors report Llama 2-70B WikiText-2 perplexity increase at most 0.47, retaining 99% relative zero-shot performance; hardware results specific to batch and kernel. (§3.4, §4, §5.1–5.3, Appendix A).

Giới hạn: Pre-norm architecture and finite precision parity, rotation overhead and support for newer models require verification; W4A4 KV4 not directly comparable with W4A16.

Đối chứng đề xuất: Compare unrotated GPTQ/RTN, random rotation, and learned rotation under identical tensor targets, group size, calibration and kernel; validate FP parity first.

Nguồn: https://arxiv.org/html/2404.00456

