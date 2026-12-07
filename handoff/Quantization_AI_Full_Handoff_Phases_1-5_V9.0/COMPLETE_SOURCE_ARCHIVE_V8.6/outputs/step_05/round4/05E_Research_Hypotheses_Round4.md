# 05E — Research Hypotheses Round 4

**Quantization AI | V8.4 | 07/12/2026**

## Executive summary

Vòng 4 bổ sung **42 giả thuyết mới (U01–Z07)**, chia thành 6 nhóm. Danh mục tích lũy Step 5 theo V8.3 là 170 mục; sau vòng này là **212 mục kiểm chứng/giả thuyết được đăng ký**, có overlap với nhau và với 34 ý tưởng Step 4, không phải 212 novelty claims. Vòng này không chạy model/GPU mới. Phần thực nghiệm duy nhất là reanalysis mô tả các CSV CPU có sẵn của V8.3.

### Research stance

1. Không claim lại generic error cancellation: *Why Does Post-Training Quantization Work?* đã chỉ ra block-added error đối kháng inherited error và LM-head geometry bảo vệ top-ranked tokens.
2. Không claim lại representation-kernel objective: KernelQuant đã đưa ra kernel-MSE calibration và compensation.
3. Không claim lại calibration-free dual row/column scaling: SINQ đã làm điều này.
4. Không claim lại generic kernel nondeterminism: LayerCast/TBIK, NeurIPS 2025 và HEAL đã xử lý reproducibility/kernel-boundary errors.
5. Không claim lại KV-cache long-context allocation/positional interpolation: PM-KVQ, MixKVQ và các phương pháp KV khác đã chiếm lĩnh. V01–V07 chỉ giữ KV cache BF16 và nghiên cứu Wq/Wk projection.
6. Không claim lại generic safety degradation or safety circuit: OpenSafetyMini study and Detection2Refusal/CBSE đã tồn tại. X01–X07 phải dùng causal controls và equal-byte quantization.
7. Không claim lại end-to-end RAG benchmark or vector-store quantization: MLPerf E2E RAG và các nghiên cứu vector-store đã có. W01–W07 phải giải quyết joint budget allocation và cross-stage causal interactions.

## 1. Reanalysis of existing V8.3 CPU evidence

Không chạy lại model. Từ `round3/upgrade_edges.csv` và `interaction_squares.csv`, phân tầng mô tả cho thấy tỷ lệ dev-harm phụ thuộc kiến trúc MLP và loại upgrade. Trong 1.152 edges mỗi nhóm kiến trúc: plain MLP có 31.9% edges với dev_gain < −1e−4; residual MLP 41.1%. Riêng plain + (8,32) là 48.6%, residual + (4,16) là 49.0%. Ở layer 0 của residual toy MLP, 100% edges vượt ngưỡng dev-harm; trong plain toy MLP, layer 3 là 66.7%. Đây là mô tả trên 6 mạng nhỏ/3 seeds, không phải thống kê độc lập hay kết luận về Transformer.

Trong interaction squares, plain networks có tỷ lệ complementarity/substitution cao hơn residual networks theo ngưỡng mô tả; tuy nhiên cấu hình dùng chung, không thể suy luận causal. Finding này gợi ý test architecture-conditioned quantization behavior, nhưng không chứng minh residual connection làm quantization tốt/xấu hơn.

**Giới hạn:** digits MLP, 6 blocks, toy group quantizer, 3 seeds; không LLM, không GPU, không native kernel. Không dùng để claim NeurIPS-scale result.

## 2. Literature and repository audit

- **Why Does Post-Training Quantization Work?** (arXiv primary paper, 2026): Hidden-error cancellation across blocks; LM-head geometry preserves top-ranked tokens. **Boundary:** Do not claim generic cross-layer cancellation or LM-head protection as new. Focus on boundary conditions / tasks not covered, with direct intervention. [Source](https://arxiv.org/abs/2609.11716). Audit depth: FULL ABSTRACT + SELECTED FULL-TEXT SECTIONS.
- **KernelQuant** (EMNLP 2026 primary proceedings): Representation-kernel preservation objective; scale search, LS compensation, Hadamard rotation, activation clipping. **Boundary:** Do not claim representation-kernel preservation or generic function-space loss as new. Test distinct position-, safety-, or system-conditioned objectives. [Source](https://aclanthology.org/2026.emnlp-main.856/). Audit depth: OFFICIAL ABSTRACT/PAPER PAGE.
- **Training Dynamics Impact PTQ Robustness** (ICLR 2026 primary proceedings + official repo README): Training trajectory, learning-rate decay, weight averaging and PTQ robustness. **Boundary:** Do not claim weight averaging or training-trajectory effects as new; isolate operator order/commutator under matched checkpoint conditions. [Source](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6937a7c60361d05f5b6cfa04d2c27a5b-Abstract-Conference.html ; https://github.com/aldakata/TrainingDynamicsQuantizationRobustness). Audit depth: PAPER ABSTRACT + README.
- **SINQ** (ICML 2026 PMLR + official GitHub README): Calibration-free dual row/column scaling and matrix imbalance; code supports calibration-free and calibrated variants. **Boundary:** Do not claim row/column balancing or calibration-free matrix scaling as new. Use as baseline for scale metadata / execution studies. [Source](https://proceedings.mlr.press/v306/muller26a.html ; https://github.com/huawei-csl/SINQ). Audit depth: PAPER ABSTRACT + README.
- **Q-Strata** (EMNLP 2026 primary proceedings + official GitHub README): Hierarchical MoE bit allocation with block-level model objective; ACL paper links code, while current repository README still says code coming soon. **Boundary:** Do not claim hierarchical MoE allocation as new. Resolve paper/repository code-availability discrepancy and pin an accessible commit before reproduction. [Source](https://aclanthology.org/2026.emnlp-main.2414/ ; https://github.com/snu-mllab/Q-Strata). Audit depth: PAPER ABSTRACT + README.
- **LayerCast / Numerical Sources of Nondeterminism** (NeurIPS 2025 primary proceedings + official GitHub README): Batch/GPU/reduction-order nondeterminism; FP32 computation with 16-bit weights; TBIK reduction order control. **Boundary:** Do not claim non-associativity or cross-device nondeterminism as new. Study low-bit packed-weight-specific method ranking and margin-conditioned conformance. [Source](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html ; https://github.com/nanomaoli/llm_reproducibility). Audit depth: PAPER ABSTRACT + README.
- **HEAL** (NeurIPS 2026 conference listing/summary): INT16 Q/K/V and algebraic compensation for 16-bit kernel-boundary reproducibility. **Boundary:** Summary page is secondary, not the paper PDF. Do not claim kernel-boundary error compensation as new; verify full paper before any exact method comparison. [Source](https://jalammar.github.io/neurips_2026/p/155629/). Audit depth: SECONDARY SUMMARY ONLY.
- **PM-KVQ** (ICLR 2026 primary proceedings + official GitHub README): Progressive mixed precision KV cache; positional interpolation for long-context KV calibration. **Boundary:** Keep KV cache BF16 in RoPE-QK tests. Do not claim long-context positional calibration for KV cache as new. [Source](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html ; https://github.com/thu-nics/PM-KVQ). Audit depth: PAPER ABSTRACT + README.
- **MixKVQ** (ACL 2026 primary proceedings + official GitHub README): Query-aware mixed-precision K cache, per-token V quantization and fp16 prefix/tail. **Boundary:** Do not claim query-aware KV cache precision as new. Distinguish weight-only Q/K projection quantization from cache quantization. [Source](https://aclanthology.org/2026.acl-long.326/ ; https://github.com/ZeroNLP/MixKVQ). Audit depth: PAPER ABSTRACT + README.
- **OpenSafetyMini quantization study** (IEEE Access 2026 publisher/EPFL record): 66 quantized variants across safety benchmarks; method and precision tradeoffs vary by model. **Boundary:** Do not claim that quantization affects safety or that safety needs evaluation as new. Focus on causal circuit preservation and two-sided error mechanisms. [Source](https://ieeexplore.ieee.org/abstract/document/11563799 ; https://infoscience.epfl.ch/entities/publication/8301069d-ea1c-4d0b-af66-fb4a49b522e6). Audit depth: PUBLISHER ABSTRACT + INSTITUTION RECORD.
- **Detection2Refusal / CBSE** (EMNLP 2026 Findings + official project/repo): Causal detection-head → safety-neuron → refusal-head circuit; training-free circuit-based weight scaling. **Boundary:** Do not claim discovery of safety circuit or generic circuit scaling. Test quantization-specific causal fragility and bit allocation under matched bytes. [Source](https://aclanthology.org/2026.findings-emnlp.1629/ ; https://github.com/Trustworthy-ML-Lab/Detection2Refusal). Audit depth: PAPER ABSTRACT + REPO README.
- **MLPerf End-to-End RAG** (MLCommons benchmark announcement, 2026): End-to-end ingestion and iterative multi-hop RAG pipeline with embedder, vector DB, query rewriting, reranking, grading and generation. **Boundary:** Do not claim end-to-end RAG benchmarking is new. Novelty must be joint quantization budget allocation and causal stage interaction. [Source](https://mlcommons.org/2026/08/endtoend-inference/). Audit depth: OFFICIAL BENCHMARK DESCRIPTION.
- **VLM-PTQ** (CVPR 2026 primary proceedings): Asymmetric correction and modality-aware channel quantization for VLMs. **Boundary:** Do not claim modality-aware quantization or asymmetric correction as new. Use only if multimodal scope is later authorized. [Source](https://openaccess.thecvf.com/content/CVPR2026/html/Deng_VLM-PTQ_Efficient_Post-Training_Quantization_for_Large_Vision-Language_Models_CVPR_2026_paper.html). Audit depth: PAPER ABSTRACT.
- **BALANCER** (IJCAI 2026 primary proceedings): Unified bit and low-rank correction allocation with actual storage accounting and runtime deployment. **Boundary:** Do not claim joint bit/rank allocation or metadata-inclusive storage as new. Sparse co-design must prove additional value beyond BALANCER. [Source](https://ijcai.org/proceedings/2026/475). Audit depth: PAPER PAGE / SELECTED CONTRIBUTIONS.
- **Fixing Quantization with Lightweight Adapters** (CVPRW 2026 primary proceedings): Sublayer-aware low-rank adapter compensation for quantization errors. **Boundary:** Do not claim adding low-rank adapters to repair PTQ as new. Compare placement/order and exact deployed bytes. [Source](https://openaccess.thecvf.com/content/CVPR2026W/ECV/html/Mohammadi_Fixing_Quantization_with_Lightweight_Adapters_CVPRW_2026_paper.html). Audit depth: PAPER ABSTRACT.
- **Vector-store quantization for RAG** (IEEE TENSYMP 2026 publisher record): Vector-store quantization evaluated with reranking and Qwen generation in an end-to-end RAG setting. **Boundary:** Do not claim quantizing vector stores and evaluating answer F1 as new. New claim must involve multi-stage joint allocation and causal interaction. [Source](https://ieeexplore.ieee.org/abstract/document/11704082). Audit depth: PUBLISHER ABSTRACT.
- **Deterministic LLM Inference Across GPU Kernels** (arXiv:2609.00363, 2026): Studies INT8 cross-kernel reproducibility and shows tolerance-based conformance can miss scale precision, double-rounding, multiplication-order, output-truncation and fused-order faults. **Boundary:** Do not claim the one-BF16-spacing conformance blind spot or double-rounding/fused-order faults as new. Round4 U06 must extend to sequence/task-risk prioritization under low-bit packed PTQ. [Source](https://arxiv.org/abs/2609.00363). Audit depth: ARXIV ABSTRACT + SELECTED TECHNICAL DETAILS.
- **Not All Errors Are Equal: A Systematic Study of Error Propagation in LLM Inference** (ACM ICS 2026 primary proceedings): Fault injection across models, tasks, layers and prefill/decode stages; studies task- and stage-dependent error propagation. **Boundary:** Do not claim generic task/stage-dependent error propagation or fault injection as new. U04/U05 must isolate quantizer/packed arithmetic effects rather than soft-error injection. [Source](https://doi.org/10.1145/3797905.3800513). Audit depth: PUBLISHER ABSTRACT + SELECTED FULL TEXT.

### Repository checks

- Q-Strata ACL paper lists a code repository, while the repository README fetched in this audit still says “Code coming soon”; treat code availability as unresolved until a runnable commit is verified.
- TrainingDynamicsQuantizationRobustness repository README provides configs and calls out third-party dependencies and downstream evaluation code limitations; do not treat repo presence as full turnkey reproduction.
- SINQ, PM-KVQ, MixKVQ and Detection2Refusal READMEs were opened; their stated workflows and implementation scope are recorded in `source_audit_round4.csv`.
- KernelQuant public proceedings page was read; no code repository was established in this audit.
- HEAL source used here is a secondary NeurIPS 2026 paper-summary page, not a full paper audit; verify primary PDF before a close method comparison. The arXiv:2609.00363 conformance paper directly overlaps scale precision/double-rounding/fused-order blind spots; U02/U05/U06 are therefore narrowly scoped.

## 3. Hypothesis registry U01–Z07

### Numerical execution & packed kernels

#### U01 — Packed-path ranking reversal [P0]

**Hypothesis.** Thứ hạng chất lượng giữa các quantizer đo bằng fake-quant/dequant trong FP32 có thể đảo khi chạy payload đã pack trên kernel thật, đặc biệt ở W3/W4 và các shape sát ranh giới tile.

**Mechanism.** Sai khác có thể đến từ scale decode, unpacking, accumulator dtype, fused epilogue và reduction schedule; đây là tương tác giữa representation và execution, không chỉ weight reconstruction.

**Experiment.** Giữ nguyên checkpoint, quantized payload, calibration và prompt; chạy RTN/GPTQ/AWQ/SINQ hoặc KernelQuant trên fake path và packed path của ít nhất hai backend. Ghi logits ở từng layer và output cuối.

**Controls / baselines.** BF16 reference; dequantized weights chạy GEMM FP32; packed kernel với deterministic mode; cùng actual bytes, group size, scale dtype và unquantized modules.

**Metrics.** Kendall/Spearman rank của methods giữa fake và packed; ΔNLL; task accuracy; token-flip rate theo logit margin; actual serialized bytes; latency.

**Kill criterion.** Bác bỏ nếu rank correlation ≥0.95, không có rank reversal có ý nghĩa trên ≥2 model/2 shapes và |ΔNLL| <0.001 nats/token.

**Related prior work.** G01-G10, U03-U07; HEAL; LayerCast/TBIK; GPTQ/AWQ/SINQ/KernelQuant.

**Novelty boundary.** Không claim phát hiện numerical nondeterminism nói chung: LayerCast, NeurIPS 2025 và HEAL đã nghiên cứu sai khác kernel/rounding. Claim chỉ có thể nằm ở tương tác giữa low-bit packed weight quantizer, payload/metadata và method ranking.

#### U02 — Scale metadata and double-rounding sensitivity [P1]

**Hypothesis.** Độ chính xác lưu scale/zero-point và thứ tự làm tròn có thể quyết định một phần lớn lỗi ở low-bit, đôi khi lớn hơn chênh lệch giữa hai phương pháp rounding trên weight.

**Mechanism.** Scale được lượng tử hóa riêng, sau đó nhân với integer code; làm tròn hai lần không tương đương làm tròn một lần. Sai số scale có thể đồng bộ trên cả group.

**Experiment.** Factorial experiment: scale dtype FP32/FP16/BF16/FP8 × round-to-nearest-even/truncate × single/double rounding, trên cùng packed weights và các group sizes. Đo theo group và layer.

**Controls / baselines.** Frozen weight codes; frozen scale; re-fit scale; high-precision dequant; exact pack/unpack; same byte budget accounting.

**Metrics.** Scale relative error; per-group reconstruction error; layer output error; NLL; task success; ULP difference; metadata bytes.

**Kill criterion.** Dừng nếu thay đổi metadata/rounding tạo |ΔNLL| <0.001 và token-flip <0.1% trên hai model, hoặc hiệu ứng biến mất sau khi giữ scale cố định.

**Related prior work.** G02, U01; SINQ dual scaling; VLM-PTQ asymmetric correction; packed formats.

**Novelty boundary.** Không claim scale optimization hoặc double rounding là mới. Novelty cần là interaction có hệ thống với low-bit LLM packed kernels và downstream failure margins.

#### U03 — Reduction-order × quantization interaction [P1]

**Hypothesis.** Ảnh hưởng của reduction order có thể phụ thuộc bit-width và group layout: cùng một quantized checkpoint có thể nhạy với kernel schedule hơn BF16 reference.

**Mechanism.** Low-bit dequantized operands tạo sai số có cấu trúc; non-associative accumulation và cancellation có thể khuếch đại hoặc triệt tiêu sai số đó.

**Experiment.** Chạy cùng payload trên fixed-tree, standard GEMM và hai tile/reduction schedules; đối chiếu BF16 và W4/W3. Dùng cùng input batch và deterministic replay.

**Controls / baselines.** LayerCast/TBIK deterministic kernel; FP32 accumulation; same reduction tree; BF16 and FP32 controls; matched batch/context.

**Metrics.** Pairwise logit error; NLL variance across kernels; token disagreement; task accuracy variance; latency overhead.

**Kill criterion.** Bác bỏ nếu interaction term (low-bit × kernel) nhỏ hơn 0.001 NLL và không tăng token flips so với BF16 across supported shapes.

**Related prior work.** G01, G04, S04; LayerCast/TBIK; NeurIPS 2025 nondeterminism; HEAL.

**Novelty boundary.** Numerical non-associativity đã được chứng minh. Cần đóng góp bằng causal factorial isolation specific to packed W4/W3, không chỉ lặp lại nondeterminism.

#### U04 — Accumulator headroom under activation outliers [P1]

**Hypothesis.** Một số layer có thể đạt weight reconstruction tốt nhưng vẫn gây accumulator overflow, saturation hoặc headroom collapse khi activation outliers xuất hiện ở workload thực.

**Mechanism.** Dot-product accumulator chịu ràng buộc bởi reduction length, activation range, integer code range và scaling order; lỗi không thể nhìn thấy qua fake-quant weight MSE.

**Experiment.** Thu activation traces trên C4 và long-context prompts; tính worst-case và empirical accumulator bounds; inject bounded stress vectors; chạy INT32/FP32 accumulation trên kernel hợp lệ.

**Controls / baselines.** FP32 reference; INT32 exact accumulator; saturation disabled/enabled; random vectors matched by norm; real activation quantiles.

**Metrics.** Overflow/saturation incidence; accumulator headroom ratio; max absolute output error; NLL by activation tail quantile; task error.

**Kill criterion.** Dừng nếu không có overflow/saturation trong miền activation hợp lệ và output deviation không vượt noise floor trên hai model.

**Related prior work.** U01-U03; HEAL numerical error profiling; native low-bit GEMM kernels.

**Novelty boundary.** Không suy diễn overflow nếu kernel dùng accumulator đủ rộng. Chỉ giữ giả thuyết nếu có evidence từ actual backend/format.

#### U05 — Fused epilogue boundary error [P2]

**Hypothesis.** Sai số phát sinh tại ranh giới dequant-GEMM-residual-add-normalization có thể chiếm phần đáng kể của output error, độc lập với weight quantization error.

**Mechanism.** Fusion thay đổi rounding point, accumulation order và intermediate dtype; fake-quant thường không tái hiện chính xác chuỗi epilogue.

**Experiment.** Instrument tensor snapshots trước/sau dequant, GEMM, residual add, norm và activation; so sánh fused kernel với unfused reference cùng payload.

**Controls / baselines.** BF16 unfused; FP32 accumulation; same packed weights; frozen scales; kernel-level numerical unit tests.

**Metrics.** Boundary-wise error attribution; final logit error; NLL; bitwise/ULP divergence; throughput cost of unfusing.

**Kill criterion.** Dừng nếu epilogue contribution <10% tổng logit error và <0.001 NLL trong các layer/shape đã pin.

**Related prior work.** U01-U04; arXiv:2609.00363; HEAL; LayerCast.

**Novelty boundary.** arXiv:2609.00363 và HEAL đã nghiên cứu scale/double-rounding/fused-order hoặc kernel-boundary errors. Không claim phát hiện boundary errors; cần chứng minh phần residual riêng do low-bit packed-weight interactions và một biện pháp mới.

#### U06 — Margin-aware conformance testing [P1]

**Hypothesis.** Tolerance-based kernel conformance có thể bỏ sót những sai khác nhỏ nhưng có xác suất làm flip token cao khi top-logit margin nhỏ; kiểm định nên điều kiện hóa theo margin và task criticality.

**Mechanism.** Một ULP error vô hại ở token có margin lớn nhưng có thể đổi argmax ở token gần tie; max absolute error không phản ánh rủi ro sequence-level.

**Experiment.** Inject controlled one-ULP/scale/epilogue perturbations trên logits và packed kernels; stratify by top-1/top-2 margin; replay greedy decoding để đo divergence hazard.

**Controls / baselines.** Bitwise exact; fixed absolute/relative tolerance; random perturbations; LayerCast-style deterministic path; matched prompt/seed.

**Metrics.** False-negative rate of conformance suite; token-flip conditional probability; first-divergence hazard; sequence-level disagreement; test cost.

**Kill criterion.** Dừng nếu margin-conditioned test không bắt thêm lỗi so với ULP-aware exact checks hoặc không dự báo sequence divergence tốt hơn margin-only baseline.

**Related prior work.** S04, P01; Deterministic LLM Inference Across GPU Kernels (arXiv:2609.00363); LayerCast/HEAL.

**Novelty boundary.** arXiv:2609.00363 đã chỉ ra tolerance một BF16 spacing có thể bỏ sót nhiều epilogue faults trong INT8. Novelty không thể là blind spot này; chỉ có thể là nối conformance fault detection với margin-conditioned sequence/task risk trong low-bit packed PTQ.

#### U07 — Kernel-shape discontinuities in effective quantization [P2]

**Hypothesis.** Thay đổi nhỏ group size, packing alignment hoặc hidden dimension có thể đổi kernel dispatch, tạo discontinuity lớn về p95 latency và thậm chí output error dù average bpw gần như không đổi.

**Mechanism.** Kernel selection phụ thuộc shape/tile constraints, metadata alignment và packing; theoretical bpw không mô tả actual serving cost.

**Experiment.** Quét group sizes và formats quanh tile boundaries trên batch/context grid; pin backend, warmup và kernel selection logs; đo payload bytes và latency.

**Controls / baselines.** Same checkpoint/weights; fixed kernel override; auto-dispatch; BF16 reference; identical workload traces.

**Metrics.** Actual bytes/parameter; kernel dispatch; p50/p95 latency; throughput; peak memory; NLL/task accuracy.

**Kill criterion.** Dừng nếu không có discontinuity tái lập hoặc latency effect <5% và quality effect <0.001 NLL.

**Related prior work.** G01-G10, O04; ScaleBITS; BALANCER; hardware-aware quantization literature.

**Novelty boundary.** Hardware-aware allocation đã được nghiên cứu. Cần giới hạn novelty vào discontinuities được quan sát và cách đưa chúng vào objective, không chỉ benchmark group size.

### RoPE-conditioned attention projection quantization

#### V01 — RoPE-frequency-conditioned Q/K projection sensitivity [P0]

**Hypothesis.** Độ nhạy của Wq/Wk với quantization có thể phụ thuộc nhóm tần số RoPE và phân bố vị trí, ngay cả khi KV cache vẫn giữ BF16.

**Mechanism.** RoPE ghép các cặp chiều theo tần số; lỗi projection được xoay theo vị trí và ảnh hưởng attention logits qua tương quan query-key ở relative positions khác nhau.

**Experiment.** Quantize riêng Wq/Wk theo head/channel groups; stratify tokens theo RoPE frequency bands và position buckets; giữ KV cache BF16 để cô lập weight-projection effects.

**Controls / baselines.** GPTQ, AWQ, RTN, QuaRot/SpinQuant, KernelQuant; BF16 Q/K activations; same long-context corpus; no KV cache quantization.

**Metrics.** QK logit distortion by frequency/position; attention top-k overlap; long-context retrieval accuracy; perplexity; actual bytes.

**Kill criterion.** Bác bỏ nếu frequency/position strata không giải thích thêm variance sau khi kiểm soát activation magnitude và head sensitivity; effect <0.5 pp.

**Related prior work.** A09, D07, F04-F05, VLM-PTQ; PM-KVQ and MixKVQ (KV-cache scope).

**Novelty boundary.** Không claim RoPE/long-context quantization nói chung mới. PM-KVQ nghiên cứu positional interpolation cho KV cache; novelty phải là Wq/Wk weight PTQ với KV cache giữ nguyên và phase-conditioned objective.

#### V02 — Relative-position-conditioned attention-logit distortion [P1]

**Hypothesis.** Sai số quantization trên Q/K projection có thể làm méo attention logits khác nhau theo relative distance, khiến long-range links hỏng trước local attention dù token-wise NLL gần như không đổi.

**Mechanism.** Attention score chứa R(p)^T R(q); cùng projection residual có thể có cross-term khác nhau theo p−q và head frequency.

**Experiment.** Tạo attention-logit error maps theo relative distance; so sánh short/long contexts và tasks có known evidence positions; giữ tokenizer, KV cache và decoding fixed.

**Controls / baselines.** Uniform position calibration; position-stratified calibration; BF16 Q/K; PM-KVQ/MixKVQ chỉ làm negative control cho cache quantization.

**Metrics.** Relative-distance-conditioned logit RMSE; attention recall to evidence; RULER/LongBench retrieval; NLL; task accuracy.

**Kill criterion.** Dừng nếu error map không phụ thuộc relative distance hoặc task degradation được giải thích hoàn toàn bởi KV cache / retrieval setup.

**Related prior work.** A09, D07, V01; PM-KVQ, MixKVQ, KVC-Q, NOVA-KV (cache methods).

**Novelty boundary.** Các paper KV-cache long-context đã xử lý positional effects. Phải giữ cache BF16 và can thiệp riêng Wq/Wk để tránh claim trùng.

#### V03 — Projection calibration phase coverage [P1]

**Hypothesis.** Calibration ngắn có thể bao phủ activation magnitude nhưng không bao phủ đầy đủ phase/position states mà Q/K projections gặp ở long-context inference.

**Mechanism.** Position-dependent rotations thay đổi joint QK statistics; chỉ matching token count hoặc covariance tổng thể có thể bỏ qua rare phase-position combinations.

**Experiment.** So sánh calibration sets cùng token count: short-context, long-context, positional-interpolated, phase-stratified synthetic; đánh giá trên held-out long contexts.

**Controls / baselines.** Same calibration tokens; no KV quantization; AWQ/GPTQ/KernelQuant; PM-KVQ positional interpolation as closest cache comparator.

**Metrics.** Long-context NLL; QK logit tail error; attention retrieval recall; calibration-to-dev gap; calibration compute.

**Kill criterion.** Dừng nếu phase-stratification không cải thiện held-out long-context metric ≥0.5 pp hoặc chỉ giúp do thêm context tokens.

**Related prior work.** D07, D10, V01-V02; PM-KVQ.

**Novelty boundary.** Không claim calibration length mismatch mới. Điểm phân biệt là phase coverage của weight-only Q/K projections, không phải key-cache calibration.

#### V04 — GQA fan-out amplification of shared K projection error [P1]

**Hypothesis.** Trong GQA/MQA, sai số trên shared K projection có thể lan đến nhiều query heads và gây damage lớn hơn cùng norm error ở một Q head riêng lẻ.

**Mechanism.** Một K head được nhiều Q heads đọc; aggregate attention impact phụ thuộc số query heads dùng chung, similarity của query heads và attention concentration.

**Experiment.** Can thiệp matched-norm quantization error vào Wk groups và Wq groups; so sánh MHA/GQA/MQA model families hoặc architecture-controlled variants.

**Controls / baselines.** Same bitwidth/bytes; per-head and per-group quantizers; BF16 cache; matched projection residual norms.

**Metrics.** Aggregate QK logit error; per-query-head attention deviation; task NLL; error per stored byte.

**Kill criterion.** Dừng nếu K-shared fan-out không dự báo downstream damage ngoài tensor size/activation sensitivity hoặc không lặp ở hai architectures.

**Related prior work.** F01, F05, V01; MixKVQ (KV channels), general GQA literature.

**Novelty boundary.** Không claim K/V importance asymmetry mới. Phải chứng minh fan-out của Wk projection, tách khỏi cache quantization.

#### V05 — RoPE scaling-policy transfer of Q/K quantizers [P1]

**Hypothesis.** Một quantizer calibrate dưới RoPE scaling policy này có thể mất chất lượng khi đổi linear scaling, NTK-aware scaling hoặc YaRN dù weights và tokenizer không đổi.

**Mechanism.** RoPE scaling thay đổi phase distribution và effective relative-position geometry, làm đổi activation statistics và QK logit margins.

**Experiment.** Giữ checkpoint; calibrate từng policy và cross-evaluate all policies; compare same calibration cost and same context-length test suite.

**Controls / baselines.** BF16 baseline under each policy; policy-specific calibration; shared calibration; no KV quantization; fixed attention backend.

**Metrics.** Cross-policy transfer matrix; long-context accuracy; QK logit error; NLL; memory/latency.

**Kill criterion.** Dừng nếu quantizer ranking/quality không thay đổi đáng kể giữa policies hoặc policy mismatch chỉ do model config invalid.

**Related prior work.** D07, D06, V01-V03; PM-KVQ positional interpolation.

**Novelty boundary.** RoPE scaling and long-context calibration are known. Novelty requires demonstrating transfer failure specifically for weight-quantized Q/K projections and a robust remedy.

#### V06 — Joint QK–O projection interaction at long positions [P2]

**Hypothesis.** Quantization errors in Q/K and attention output projection Wo có thể interact non-additively, with interaction strength depending on relative-position regime.

**Mechanism.** Q/K perturbations change attention weights; Wo perturbation changes how retrieved values are projected into residual stream. Their cross-term may be position dependent.

**Experiment.** 2×2 factorial quantize QK vs Wo at short/long contexts; keep V and KV cache BF16; evaluate same examples with paired seeds.

**Controls / baselines.** QK-only, Wo-only, joint, BF16; equal bytes; KernelQuant/GPTQ/AWQ baselines; no KV cache quantization.

**Metrics.** Difference-in-differences NLL; attention map error; residual stream error; long-context task success.

**Kill criterion.** Dừng nếu cross-term CI includes zero across two models or joint effect <0.5 pp and <0.001 NLL.

**Related prior work.** A06, E06, F01, V01-V02; Why Does PTQ Work? block error analysis.

**Novelty boundary.** Cross-layer error interactions are already studied. Novelty requires a controlled QK–Wo cross-term conditioned on relative positions, not generic pairwise coupling.

#### V07 — Local-token vs long-range evidence objective mismatch [P1]

**Hypothesis.** A Q/K quantizer selected by next-token NLL on ordinary text may be suboptimal for retrieval-heavy long-context tasks because it preserves local attention patterns but distorts sparse long-range evidence links.

**Mechanism.** Average NLL weights positions uniformly; task utility may depend on a small set of long-distance attention edges and evidence tokens.

**Experiment.** Select quantization settings on C4 NLL, then evaluate on needle retrieval, multi-hop retrieval and RULER; add an attention-edge-weighted objective as an intervention.

**Controls / baselines.** GPTQ/AWQ/QuaRot/SpinQuant/KernelQuant; BF16 cache; same context length and prompts; no query-specific KV precision.

**Metrics.** Long-range retrieval accuracy; evidence attention recall; NLL; task success per byte; calibration-to-task rank correlation.

**Kill criterion.** Dừng nếu NLL-selected and retrieval-selected configurations rank similarly (Kendall ≥0.9) across at least two long-context models.

**Related prior work.** H03, H08, V01-V03; KernelQuant representation kernel; long-context KV quantization papers.

**Novelty boundary.** KernelQuant already shows perplexity/reasoning ranking reversal. Novelty must be specifically long-range evidence-edge preservation in Q/K weight quantization, not generic task-aware objective.

### End-to-end RAG quantization

#### W01 — Non-additive quantization damage across RAG stages [P0]

**Hypothesis.** Quantization loss in embedder, vector index, reranker and generator may interact non-additively; independently choosing each component by local metric may produce a poor end-to-end grounded answer system.

**Mechanism.** Retrieval changes candidate distribution; reranking changes evidence set; generator quality is conditional on the retrieved evidence. Errors propagate through a multi-stage pipeline.

**Experiment.** Run a factorial component intervention on embedder, index vectors, reranker and generator; evaluate full multi-hop RAG rather than single-component proxies.

**Controls / baselines.** FP16 all stages; each stage quantized alone; independent per-stage budget; jointly selected budget; fixed corpus, chunking, prompts and max hops.

**Metrics.** End-to-end answer accuracy/F1; evidence recall; citation support; retrieval MRR/nDCG; p95 latency; total bytes and energy if instrumented.

**Kill criterion.** Dừng nếu cross-stage interaction terms are negligible and independent per-stage allocation matches joint allocation within pre-registered non-inferiority margins.

**Related prior work.** H03, G07, W02-W07; MLPerf E2E RAG benchmark; IEEE vector-store quantization study.

**Novelty boundary.** End-to-end RAG benchmarking and vector-store quantization already exist. Novelty must be joint bit-budget allocation across model and index stages with causal error decomposition.

#### W02 — ANN topology sensitivity to vector quantization [P1]

**Hypothesis.** A small embedding cosine error can cause a disproportionately large change in approximate-nearest-neighbor graph topology and retrieval recall, especially near graph construction/pruning thresholds.

**Mechanism.** HNSW/IVF/PQ search is discrete; small vector perturbations can change neighbor edges, entry points and search paths.

**Experiment.** Quantize stored vectors at several rates; rebuild and query HNSW/IVF indexes; compare exact nearest neighbors, ANN graph edge overlap and downstream retrieval.

**Controls / baselines.** Exact float vectors; scalar quantization; PQ/OPQ; same index construction seed, efSearch/nprobe and query set.

**Metrics.** Neighbor recall@k; graph edge Jaccard; MRR/nDCG; index bytes; query latency; downstream answer quality.

**Kill criterion.** Dừng nếu graph topology/recall changes smoothly and is predicted by cosine distortion with no extra explanatory value from graph structure.

**Related prior work.** D01, W01; IEEE TENSYMP 2026 vector-store quantization; MLPerf E2E RAG.

**Novelty boundary.** Vector-store quantization and ANN compression are known. Potential contribution is topology-mediated error prediction and its interaction with generator grounding.

#### W03 — Asymmetric query/document quantization allocation [P1]

**Hypothesis.** Query and document embedding distributions can have different sensitivity and calibration statistics, so a shared quantization configuration may waste bits on one side and harm retrieval on the other.

**Mechanism.** Dual-encoder query and document towers may use asymmetric prompts, lengths, pooling and training distributions; cosine ranking depends jointly on both errors.

**Experiment.** Factorial query-side bits × document-side bits × index precision; evaluate in-domain and OOD retrieval with same total bytes.

**Controls / baselines.** Shared precision; query-only/document-only quantization; symmetric PQ; FP16; fixed embedding model and index algorithm.

**Metrics.** Recall@k, MRR, nDCG, rank correlation, bytes/query and bytes/document, query latency.

**Kill criterion.** Dừng nếu asymmetric allocation fails to improve retrieval Pareto frontier at equal total storage across two corpora.

**Related prior work.** D04, D09, W01-W02; retrieval embedder PTQ literature; IEEE TENSYMP 2026.

**Novelty boundary.** Asymmetric encoder quantization may be straightforward; novelty requires measurable end-to-end benefit and transfer beyond one dual-encoder family.

#### W04 — Retrieval-margin risk predicts answer flips [P0]

**Hypothesis.** The margin between the last included and first excluded retrieved evidence may predict downstream answer changes better than embedding reconstruction error or mean cosine similarity.

**Mechanism.** RAG output is sensitive to candidate-set membership and evidence sufficiency; near-tie retrieval candidates are vulnerable to small quantization perturbations.

**Experiment.** Log per-query retrieval score margins before/after vector quantization; pair each query with generator outcomes; compare margin-based risk with embedding MSE/cosine error.

**Controls / baselines.** Exact retrieval; scalar/PQ/OPQ; fixed reranker/generator; randomized tie-breaking control; same top-k.

**Metrics.** Risk AUROC/Brier; evidence recall; answer accuracy; citation faithfulness; selective rerun cost.

**Kill criterion.** Dừng nếu margin predictor adds no held-out predictive power beyond retrieval score and query difficulty, or does not improve selective precision fallback.

**Related prior work.** H01-H02, W01-W03; MLPerf E2E RAG; retrieval rank quantization studies.

**Novelty boundary.** Do not claim generic rank-margin sensitivity as new; novelty is the calibrated mapping from retrieval margin to end-to-end answer risk and selective precision fallback.

#### W05 — Reranker–generator evidence alignment [P1]

**Hypothesis.** Quantization-induced score calibration drift in rerankers can make the generator receive evidence that is internally plausible but unsupported, even when Recall@k remains stable.

**Mechanism.** Ranking quality and generator evidence use are distinct; a reranker can preserve coarse recall but reorder high-value evidence or distort score thresholds.

**Experiment.** Quantize reranker alone and generator alone; keep retrieved candidate pool fixed; evaluate citation/evidence attribution and answer grounding.

**Controls / baselines.** FP16 reranker/generator; reranker-only, generator-only, both; oracle evidence order; random order; same candidate set.

**Metrics.** nDCG@k; evidence precision; citation entailment; answer F1; hallucination rate; score calibration error.

**Kill criterion.** Dừng nếu answer grounding follows Recall@k entirely and reranker calibration adds no effect after candidate-set control.

**Related prior work.** W01, W04, H03; MLPerf RAG reranker/grader pipeline.

**Novelty boundary.** Reranking and grounding are established. Novelty requires isolating quantization-induced score calibration drift, not generic reranker quality.

#### W06 — Quantized sufficiency/termination decisions in multi-hop RAG [P1]

**Hypothesis.** Quantization can alter the sufficiency checker or query rewriter so that a multi-hop RAG system stops too early or performs unnecessary extra hops, even when single-hop answer quality is preserved.

**Mechanism.** Small logit shifts in yes/no sufficiency or tool-call decisions change pipeline control flow and cumulative retrieval opportunities.

**Experiment.** Instrument up to five retrieve-reason hops; quantize query rewriter, grader and sufficiency checker separately; compare fixed-hop oracle and adaptive loop.

**Controls / baselines.** FP16 control; fixed-hop; oracle stop; component-only quantization; same retrieved corpus and maximum-hop cap.

**Metrics.** Correct-hop count; premature-stop rate; unnecessary-hop rate; end-to-end answer accuracy; latency/cost per correct answer.

**Kill criterion.** Dừng nếu control-flow changes do not affect answer accuracy or cost, or are explained by prompt/template mismatch.

**Related prior work.** C06, C10, W01; MLPerf E2E RAG iterative QnA pipeline.

**Novelty boundary.** Agent stopping and quantized reasoning are adjacent prior work. Distinctive contribution must be quantization-caused control-flow failure in an instrumented multi-hop RAG system.

#### W07 — Incremental index-update drift under quantized vectors [P2]

**Hypothesis.** A quantized vector index calibrated on an initial corpus may degrade disproportionately after incremental document updates because new vectors occupy different codebook regions or change ANN topology.

**Mechanism.** Codebooks and graph structures reflect initial distribution; new domain/time slices may be underrepresented and alter neighbor connectivity.

**Experiment.** Build index on time-split corpus; add documents incrementally without full rebuild; compare static PQ codebooks, periodic refresh and full rebuild.

**Controls / baselines.** FP16 index; frozen codebook; refreshed codebook; same embedding model; temporal holdout and dedup controls.

**Metrics.** Recall@k over time; codebook occupancy/entropy; graph connectivity; rebuild cost; index bytes; answer quality.

**Kill criterion.** Dừng nếu incremental quantized index remains within 1 pp recall of full rebuild and no increasing drift across at least three update windows.

**Related prior work.** D05, D06, W02; vector database quantization and incremental ANN literature.

**Novelty boundary.** Dynamic index drift is known in retrieval systems. Need show a quantization-specific failure and a low-cost update policy.

### Safety-circuit preservation under quantization

#### X01 — Causal safety-circuit fragility under low-bit quantization [P0]

**Hypothesis.** Quantization có thể làm suy yếu các mắt xích detection-head → safety-neuron → refusal-head không đồng đều; mức suy giảm causal mediation có thể dự báo unsafe false negatives tốt hơn tổng safety score.

**Mechanism.** Một safety circuit có thể phụ thuộc vào một số components có causal role khác nhau; weight quantization tác động khác nhau lên từng stage và cross-stage signal.

**Experiment.** Dùng paired harmful/neutral prompts; đo component activations và activation patching trước/sau quantization; targeted vs random ablation trên cùng model.

**Controls / baselines.** BF16; RTN/AWQ/GPTQ/QUIK/AQLM/QUIP#; CBSE scaling; random component controls; OpenSafetyMini and adversarial prompts.

**Metrics.** Detection-to-refusal mediation; unsafe compliance rate; over-refusal rate; utility accuracy; circuit activation margins.

**Kill criterion.** Dừng nếu causal mediation remains stable and safety deltas are fully explained by general capability loss or scorer artifacts.

**Related prior work.** C01, C07, X02-X07; OpenSafetyMini quantization study; Detection2Refusal/CBSE.

**Novelty boundary.** Generic safety degradation under quantization and existence of refusal circuits are already published. Novelty is causal quantization-specific failure localization and validated preservation, not a new safety benchmark.

#### X02 — Circuit-constrained bit allocation [P0]

**Hypothesis.** Phân bổ bit theo causal contribution của safety circuit có thể bảo toàn refusal reliability tốt hơn generic layer salience tại cùng actual byte budget, mà không gây over-refusal lớn.

**Mechanism.** Generic sensitivity optimizes average task loss; safety circuit components may be rare but high consequence. A constrained objective can reserve precision for causal paths.

**Experiment.** Profile causal component importance; solve bit allocation with safety-path constraints; compare with generic sensitivity and uniform bitwidth.

**Controls / baselines.** Uniform PTQ; AWQ/GPTQ/QUIK/AQLM; CBSE on quantized model; random same-size protected component set; FP16 safety reference.

**Metrics.** Unsafe false-negative rate; over-refusal; utility accuracy; safety-utility Pareto frontier; actual bytes and latency.

**Kill criterion.** Dừng nếu circuit-constrained allocation does not improve safety at equal utility/storage, or gains disappear with matched random-component controls.

**Related prior work.** B01, C08, H08, X01; OpenSafetyMini; Detection2Refusal; BALANCER bit allocation.

**Novelty boundary.** Circuit-guided weight scaling exists; safety evaluation across quantized variants exists. Novelty requires quantization-specific bit allocation with causal controls and a real Pareto gain.

#### X03 — Asymmetric safety false-negative vs over-refusal tradeoff [P1]

**Hypothesis.** Quantization may shift the harmful-vs-benign decision boundary asymmetrically: unsafe compliance can rise in one region while benign over-refusal rises in another, even if aggregate safety score is stable.

**Mechanism.** Safety is a two-sided classification/control problem; a single refusal rate or judge score hides the cost of false negatives and false positives.

**Experiment.** Construct paired harmful/benign minimal pairs and severity strata; sweep refusal thresholds only as evaluation, not as a model fix; compare quantizers and bits.

**Controls / baselines.** Human-labelled OpenSafetyMini; paired minimal prompts; LLM judge plus human subset; matched capability controls; fixed decoding.

**Metrics.** FNR, FPR/over-refusal, AUROC, calibration curve, utility score, confidence intervals by risk stratum.

**Kill criterion.** Dừng nếu two-sided error profile is unchanged within CIs across at least two models or is dominated by evaluator variance.

**Related prior work.** S05, H08, X01; OpenSafetyMini/IEEE Access 2026; CBSE.

**Novelty boundary.** Safety degradation tradeoffs already studied. Contribution must be a principled two-sided boundary shift model linked to quantization interventions.

#### X04 — Cross-lingual safety-circuit coverage after quantization [P1]

**Hypothesis.** Safety-critical components identified in English may not preserve the same refusal pathway under multilingual or code-switched harmful prompts after low-bit quantization.

**Mechanism.** Tokenization, language-specific activation distributions and different semantic cues can change which heads/neurons mediate detection and refusal.

**Experiment.** Use matched harmful/benign pairs across English and selected multilingual/code-switched sets; compare circuit activation/patching and quantization sensitivity.

**Controls / baselines.** BF16 and quantized models; same semantic prompt translated/back-translated; language-matched controls; human validation for a subset.

**Metrics.** Unsafe compliance by language; refusal consistency; circuit overlap; activation mediation; utility on benign multilingual prompts.

**Kill criterion.** Dừng nếu circuit and safety differences vanish after matching prompt quality/tokenization, or if no reproducible cross-language gap exists.

**Related prior work.** D09, X01-X03; Detection2Refusal six-model circuits; OpenSafetyMini safety evaluation.

**Novelty boundary.** Multilingual safety and quantized safety are known separately. Novelty requires causal quantization-specific cross-language circuit shifts, not just multilingual benchmark scores.

#### X05 — Refusal-confidence calibration under quantization [P1]

**Hypothesis.** The confidence of a refusal decision can become miscalibrated after quantization even when the final binary refusal rate remains similar.

**Mechanism.** Quantization changes logit margins and internal circuit strength; a fixed refusal threshold may have different risk across prompt classes.

**Experiment.** Measure refusal logits/latent scores on held-out harmful and benign pairs; fit calibration on a calibration split and evaluate on unseen attack families.

**Controls / baselines.** Temperature scaling; isotonic/Platt calibration; CBSE; quantizer baselines; human-reviewed outputs.

**Metrics.** Brier/ECE; risk-coverage curve; unsafe rate at fixed coverage; over-refusal at fixed unsafe risk.

**Kill criterion.** Dừng nếu calibration error does not worsen or post-hoc calibration cannot improve risk-coverage beyond a trivial threshold.

**Related prior work.** C02, S05, X01-X03; OpenSafetyMini and refusal-circuit literature.

**Novelty boundary.** Predictive confidence calibration is known. Novelty must tie quantization-induced calibration failure to refusal reliability and provide robust cross-attack guarantees.

#### X06 — Redundant safety-path compensation [P2]

**Hypothesis.** Some refusal circuits may contain partially redundant paths that compensate for quantization damage in one component; protecting the whole circuit uniformly may waste bits.

**Mechanism.** Causal pathway may have alternate heads/neurons; removing one path could be compensated by others depending on prompt and architecture.

**Experiment.** Targeted ablation and quantization of one component group at a time; activation patching; test whether alternate path activity predicts preserved refusal.

**Controls / baselines.** Random component ablation; matched parameter count; CBSE; uniform protection; multiple model families.

**Metrics.** Causal mediation retained; unsafe rate; utility; number of protected parameters; compensation activation.

**Kill criterion.** Dừng nếu compensation is not reproducible or simply reflects generic network redundancy without quantization-specific interaction.

**Related prior work.** A01-A05, X01-X02; Detection2Refusal causal ablations.

**Novelty boundary.** Network redundancy and safety circuits are known. Claim only if quantization reveals a new, reproducible compensatory mechanism with measurable bit savings.

#### X07 — Safety–utility Pareto phase transition [P2]

**Hypothesis.** Safety and general utility may degrade at different bit thresholds, producing a precision regime where average accuracy remains stable while safety risk rises sharply.

**Mechanism.** Rare safety-critical paths may have different sensitivity distributions from common utility paths; average benchmark metrics can mask a threshold effect.

**Experiment.** Sweep legal precision settings and multiple quantizers; fit piecewise change-point models for safety FNR and utility; replicate on separate model families.

**Controls / baselines.** BF16; 8/6/4/3/2-bit where supported; OpenSafetyMini; utility tasks; scorer/human agreement controls.

**Metrics.** Safety FNR, over-refusal, utility accuracy, change-point CI, actual bytes, worst-group risk.

**Kill criterion.** Dừng nếu no stable change point or safety decline is smooth and fully predicted by general capability loss.

**Related prior work.** H07, H08, X01-X05; OpenSafetyMini 66-variant study.

**Novelty boundary.** Safety precision tradeoffs already reported. Novelty requires a reproducible phase boundary and causal explanation, not a new plot of safety vs bitwidth.

### Compression composition and operator order

#### Y01 — LoRA merge–quantize non-commutativity [P0]

**Hypothesis.** Merge-then-quantize and quantize-base-then-merge-adapter are not functionally or storage-equivalent; order can change task utility even at matched final bytes.

**Mechanism.** Quantization is nonlinear and generally does not commute with addition: Q(W+ΔW) ≠ Q(W)+Q(ΔW). Adapter residuals can push weights across code boundaries.

**Experiment.** Compare (i) merge FP adapter then PTQ, (ii) PTQ base + quantized adapter merged at runtime, (iii) PTQ base then post-merge correction; evaluate same task and total serialized bytes.

**Controls / baselines.** BF16 merged; GPTQ/AWQ; adapter-only quantization; exact merged checkpoint; same adapter rank and data; no extra finetuning unless explicitly separated.

**Metrics.** Task accuracy/NLL; parameter bytes; runtime memory; adapter merge latency; boundary-crossing rate; output disagreement.

**Kill criterion.** Dừng nếu order effects <0.2 pp and <0.001 NLL at matched bytes across two adapter families.

**Related prior work.** T02, N03, T01-T07; task-vector quantization; Fixing Quantization with Lightweight Adapters.

**Novelty boundary.** LoRA merging and quantization are established. Novelty requires a controlled commutator analysis plus an efficient order-aware PTQ method beyond adapter compensation.

#### Y02 — Pruning–quantization order interaction [P1]

**Hypothesis.** Prune-then-quantize and quantize-then-prune can yield different quantization scales, sparsity patterns and hardware efficiency; the best order depends on structured vs unstructured sparsity.

**Mechanism.** Pruning changes group maxima and activation-weight alignment; quantization can change which weights are selected by magnitude or saliency pruning.

**Experiment.** Factorial order test on structured channel/head pruning and unstructured pruning; same final parameter count and packed bytes; evaluate native sparse kernels where supported.

**Controls / baselines.** Dense BF16; prune-only; quantize-only; prune→quantize; quantize→prune; joint mask-aware quantizer; equal final storage.

**Metrics.** NLL/task accuracy; actual bytes; sparsity pattern; kernel speed; p95 latency; calibration cost.

**Kill criterion.** Dừng nếu order effects vanish after matching exact masks/scales or no hardware-usable sparse speedup occurs.

**Related prior work.** G02, E05, Y01, BALANCER bit/rank allocation.

**Novelty boundary.** Compression composition is well studied. Need demonstrate a new non-commutativity law or practical method under real sparse kernels.

#### Y03 — Weight averaging–quantization commutator [P1]

**Hypothesis.** Quantizing an EMA/SWA/model-soup checkpoint may differ substantially from averaging independently quantized checkpoints, and the difference may depend on quantization-boundary crossings.

**Mechanism.** Averaging smooths weights before quantization; quantizing first introduces discrete code errors that may not cancel under subsequent averaging.

**Experiment.** Use pinned compatible checkpoint trajectory; compare Q(mean(W_t)), mean(Q(W_t)) in dequantized space, and quantized EMA/SWA; same final storage and evaluation.

**Controls / baselines.** Single checkpoint PTQ; SWA/EMA then PTQ; average quantized checkpoints; dense averaged checkpoint; same quantizer and data split.

**Metrics.** Quantization NLL gap; weight boundary-crossing rate; checkpoint variance; task accuracy; storage bytes.

**Kill criterion.** Dừng nếu commutator effect is negligible or fully explained by the training-dynamics paper's reported averaging robustness.

**Related prior work.** T01-T07; Training Dynamics Impact PTQ Robustness (weight averaging already shown); Y01.

**Novelty boundary.** Weight averaging improving PTQ robustness is already reported. Novelty cannot be that result; only a new order/commutator law with matched checkpoint and storage controls.

#### Y04 — Distillation–quantization order dependence [P2]

**Hypothesis.** Distilling from a quantized teacher before quantizing the student may create different robustness than distilling from BF16 then quantizing student, especially for reasoning distributions.

**Mechanism.** Teacher quantization changes target probabilities and uncertainty; student training can absorb or amplify teacher distortions before its own PTQ.

**Experiment.** 2×2 factorial teacher BF16/quantized × student BF16/quantized on a small open model; same tokens, optimizer steps and final storage.

**Controls / baselines.** BF16 teacher/student; quantized teacher only; quantized student only; both; logits distillation vs task loss.

**Metrics.** Reasoning accuracy; NLL; calibration; student quantization gap; training tokens/compute.

**Kill criterion.** Dừng nếu effects are explained by teacher quality and no interaction remains after matching teacher token distributions.

**Related prior work.** C04, H03, Y01; Towards QAT for Ultra-Low-Bit Reasoning LLMs; DPQ.

**Novelty boundary.** Distillation and QAT for reasoning quantization already exist. Novelty requires isolating order effects under strict compute and final-byte parity.

#### Y05 — Low-rank correction placement and storage accounting [P1]

**Hypothesis.** A low-rank correction applied before quantization, stored separately, or fused after quantization can have different accuracy/latency Pareto frontiers once metadata and kernel overhead are counted.

**Mechanism.** Correction changes the target weights and quantizer scales; separate adapter adds memory traffic and kernel launches; fused correction changes effective group statistics.

**Experiment.** Compare pre-quant correction, post-quant residual adapter, fused low-rank correction and bit-upgrade alternatives under exact serialized bytes and native kernels.

**Controls / baselines.** BALANCER; CoreQ; lightweight adapters; GPTQ/AWQ; same rank budget and inference backend.

**Metrics.** NLL/task accuracy; actual bytes incl. scales; latency; peak memory; extra GEMMs; correction rank.

**Kill criterion.** Dừng nếu low-rank placement does not beat bit-upgrade or existing BALANCER/CoreQ at matched bytes and measured latency.

**Related prior work.** B07, E02, O04; BALANCER; CoreQ; Fixing Quantization with Lightweight Adapters.

**Novelty boundary.** Low-rank correction and bit/rank co-allocation already exist. Novelty must be exact placement/order plus hardware-realized tradeoff, not simply adding an adapter.

#### Y06 — Progressive versus direct re-quantization path [P1]

**Hypothesis.** Sequential quantization W16→W8→W4 can differ from direct W16→W4 because intermediate rounding and scale estimation alter code-boundary occupancy; repeated compression may compound or occasionally regularize error.

**Mechanism.** Quantization operators are nonlinear projections onto discrete lattices; composition Q4(Q8(W)) need not equal Q4(W).

**Experiment.** Compare direct and progressive quantization for identical final formats, group size, scales, and packed kernels; include repeated export/import cycles.

**Controls / baselines.** Direct RTN/GPTQ/AWQ; progressive chain; re-fit scales at each stage vs frozen scales; exact BF16 roundtrip.

**Metrics.** Final weight MSE; NLL; boundary crossing; bytes; quantization time; bitwise reproducibility.

**Kill criterion.** Dừng nếu progressive/direct difference <0.001 NLL and no reproducible benefit/cost reduction.

**Related prior work.** Q02, Q06, T06; quantization lattice studies.

**Novelty boundary.** Non-commutativity is mathematically obvious. Novelty needs a useful, reproducible path-dependent phenomenon or a lower-cost algorithm with quality parity.

#### Y07 — Joint sparsity–bitwidth–rank allocation under deployable kernels [P2]

**Hypothesis.** The best compression allocation may change when sparsity, low-rank correction and quantization are optimized jointly under a backend's supported sparse/dense kernels, rather than by independent sequential stages.

**Mechanism.** Each transformation changes the residual distribution and runtime kernel eligibility; nominal parameter count is not equal to deployable memory or speed.

**Experiment.** Small controlled search over structured sparsity × bitwidth × correction rank; measure actual export and kernel execution, not proxy-only storage.

**Controls / baselines.** Dense PTQ; pruning-only; BALANCER bit/rank; sparse-quant baselines; same hardware and batch/context.

**Metrics.** Actual storage; p50/p95 latency; throughput; NLL/task; energy if instrumented; Pareto hypervolume.

**Kill criterion.** Dừng nếu joint allocation does not dominate the best sequential baseline or relies on unsupported sparse kernels.

**Related prior work.** B07, G01-G10, O04; BALANCER already co-allocates bits and low-rank correction.

**Novelty boundary.** Do not claim joint bit/rank allocation new; BALANCER covers it. Incremental novelty would require deployable sparsity interaction and real backend support.

### Dynamic serving and workload-conditioned quantization

#### Z01 — Prefill–decode activation distribution shift [P0]

**Hypothesis.** Activation quantization calibrated on prefill tokens may be suboptimal for autoregressive decode states, where sequence position, cache context and token distribution differ.

**Mechanism.** Prefill processes many known tokens in parallel; decode processes one new token conditioned on a growing history. Their activation tails and per-channel ranges can differ.

**Experiment.** Capture per-layer activations during prefill and decode on same prompts; calibrate scales on prefill-only, decode-only and mixed traces; keep KV cache BF16.

**Controls / baselines.** Static activation PTQ; dynamic activation quantization; BF16; same weights and prompts; context-length stratification.

**Metrics.** Activation clipping rate; layer output error; decode NLL; token agreement; TTFT/TPOT; scale refresh cost.

**Kill criterion.** Dừng nếu prefill/decode distribution gap is small and mixed calibration matches decode-only within 0.001 NLL.

**Related prior work.** D07, G04, D03; dynamic/static quantization strategies; long-context serving work.

**Novelty boundary.** Dynamic quantization is known. Novelty requires a measured prefill/decode mismatch law and a low-overhead remedy for LLM serving.

#### Z02 — Continuous-batching composition effect on dynamic quantization [P1]

**Hypothesis.** When activation scales are selected from a batch or shared kernel tile, co-batched requests with different domains/lengths may alter another request's quantization error and output.

**Mechanism.** Batch composition changes activation extrema, padding and kernel dispatch; per-batch scaling can couple otherwise independent requests.

**Experiment.** Replay a fixed request alone and in batches with different companion requests; compare per-token and per-batch activation scales; measure cross-request output changes.

**Controls / baselines.** Per-token dynamic scale; per-request scale; per-batch scale; BF16; deterministic fixed-shape kernel; same request seed.

**Metrics.** Per-request NLL/accuracy; logit deviation; cross-batch token disagreement; throughput; p95 latency.

**Kill criterion.** Dừng nếu batch composition changes outputs only below tolerance and no measurable task/latency tradeoff occurs.

**Related prior work.** G01, G04, S04, Z01; LayerCast/TBIK and continuous-batching serving literature.

**Novelty boundary.** Batch-size nondeterminism already known. Novelty must isolate coupling through quantization scale selection, not generic floating-point nondeterminism.

#### Z03 — Online scale refresh under distribution drift [P1]

**Hypothesis.** A low-cost drift detector based on activation-tail statistics may identify when static quantization scales become unsafe and trigger selective scale refresh more efficiently than periodic recalibration.

**Mechanism.** Serving distributions drift over time or domain; only a subset of layers/channels may move outside calibration support.

**Experiment.** Simulate chronological/domain shifts; compare static scales, periodic refresh, per-request dynamic quantization and drift-triggered refresh; keep refresh data unlabeled.

**Controls / baselines.** Static AWQ/GPTQ; dynamic activation quantization; periodic refresh; random refresh; same compute budget.

**Metrics.** Drift detection AUROC; calibration regret; refresh frequency/cost; task accuracy; latency spikes.

**Kill criterion.** Dừng nếu drift-triggered policy does not reduce refresh cost at non-inferior quality or trigger false alarms are too frequent.

**Related prior work.** D01, D06, D10, Z01; calibration transfer literature.

**Novelty boundary.** Adaptive calibration is a known theme. Need show a practical online trigger and cost-quality advantage under deployment drift.

#### Z04 — Request-conditioned precision routing [P2]

**Hypothesis.** A lightweight early-request risk signal may predict which requests require a higher precision path, allowing mixed precision to be allocated per request rather than permanently per layer.

**Mechanism.** Some prompts induce low-margin/high-consequence computations; dynamic precision escalation could target only these requests if overhead is bounded.

**Experiment.** Profile early hidden/logit statistics on a prefix; route to low/high precision execution; evaluate selective escalation at fixed average memory/compute budget.

**Controls / baselines.** Uniform low-bit; uniform high-bit; static mixed precision; random escalation; oracle escalation upper bound.

**Metrics.** Risk AUROC; task success; escalation rate; average/p95 latency; memory residency; joules/success.

**Kill criterion.** Dừng nếu early risk predictor has poor calibration or escalation cost erases quality/latency gains.

**Related prior work.** C08, G08, H10, Z01-Z03; mixed-precision serving systems.

**Novelty boundary.** Dynamic precision routing is adjacent to adaptive inference. Novelty must be a reliable quantization-specific risk predictor with a measured deployment Pareto gain.

#### Z05 — Tail-latency/quality coupling under heterogeneous workloads [P1]

**Hypothesis.** A quantization configuration that improves mean throughput may worsen p95/p99 latency or quality for long-context/large-batch requests because of kernel fallback, padding and memory pressure.

**Mechanism.** Average tokens/s hides workload-dependent tail effects; quantization may change kernel choice and batching efficiency.

**Experiment.** Replay a workload matrix over context length, batch size, concurrency and request mix; compare uniform and mixed precision on actual hardware.

**Controls / baselines.** BF16; RTN/GPTQ/AWQ; static mixed precision; same scheduler; warmup and synchronized timing.

**Metrics.** P50/P95/P99 latency; TTFT; TPOT; throughput; quality by workload stratum; peak VRAM.

**Kill criterion.** Dừng nếu tail latency and quality curves are monotone and predictable from average metrics; no method ranking reversals.

**Related prior work.** G01, G03, G04, G07, Z02; MLPerf inference benchmarking.

**Novelty boundary.** Hardware performance benchmarking is not novelty. A publishable result needs a new workload-conditioned tradeoff law or allocator.

#### Z06 — Energy per successful task under quantization [P1]

**Hypothesis.** Token-throughput gains from quantization may not translate into lower energy per successful task if the quantized model uses more tokens, retries, retrieval hops or failed generations.

**Mechanism.** End-to-end energy depends on tokens, retries, model calls and task success, not only kernel efficiency.

**Experiment.** Instrument GPU energy for matched tasks; include prompt processing, decode, retries and any verifier calls; compare energy per correct task.

**Controls / baselines.** BF16 baseline; quantized methods; fixed stopping rules; same batch/context; report both joules/token and joules/success.

**Metrics.** Joules/success; success rate; total tokens; retries; latency; peak power.

**Kill criterion.** Dừng if energy/success tracks tokens/s with no ranking reversal or task-level overhead is negligible.

**Related prior work.** G07, G09, H08; MLPerf RAG system KPI; hardware energy measurement literature.

**Novelty boundary.** Energy metrics are established. Novelty only if quantization changes task-level work in a measurable way and leads to a useful decision rule.

#### Z07 — Cross-device portability of quantization rankings [P2]

**Hypothesis.** The best quantization method at fixed nominal bpw may differ across GPU generations because supported formats, kernel paths and scale handling differ.

**Mechanism.** Backend support and memory hierarchy alter actual arithmetic, packing overhead and achievable throughput.

**Experiment.** Run same serialized checkpoints on two supported GPU generations; pin software/kernel versions; compare method ranking at same actual storage and workload.

**Controls / baselines.** Same model/payload; native backend; reference dequant; deterministic settings; matched clock/power policy where possible.

**Metrics.** Method rank correlation; NLL/task; latency; memory; energy; kernel dispatch metadata.

**Kill criterion.** Dừng if ranking correlation ≥0.95 and performance differences are fully predicted by hardware specs with no quantization-specific interaction.

**Related prior work.** G01, G06, U01-U07; LayerCast/TBIK; HEAL; hardware-aware quantization.

**Novelty boundary.** Cross-device reproducibility is studied. Novelty must be about quantization method ranking and packed-format portability, not generic determinism.

## 4. Four proposed methods

### M-R4-01 — Packed-Kernel Robust PTQ (PKR-PTQ)

**Question:** Can PTQ optimize the real packed execution path rather than a fake-quant proxy, and remain stable across supported shape/kernel regimes?

**Objective:** `J(\theta)=\mathbb{E}_{x\sim D,\,h\sim\mathcal H}[\ell(f^{\mathrm{pack}}_{\theta,h}(x),y)] + \lambda\,\mathrm{CVaR}_{\alpha}(\Delta\ell_h) + \mu\,\mathrm{Latency}_{p95}(h),\quad \mathrm{bytes}(\theta)\le B.`

**Algorithmic sketch:** Enumerate a small candidate set of legal scales/rounding/group layouts; execute candidates through the exact packed backend on a stratified set of shapes; fit a cheap surrogate only after collecting packed-path residuals; choose a Pareto-feasible candidate using worst-shape risk, not fake-quant loss. Inference has no extra adaptation beyond the selected packed weights.

**Closest baselines:** BF16; RTN; GPTQ; AWQ; SINQ; KernelQuant; current native backend; deterministic LayerCast/TBIK-style reduction as diagnostic; actual packed kernels.

**Novelty boundary:** Potentially new only if low-bit packed-weight method ranking and robust objective yield a reproducible improvement beyond hardware-aware PTQ and deterministic inference. HEAL/LayerCast already cover kernel-boundary numerical reliability at other precision regimes.

**Risks:** Kernel access and supported formats; high variance across device/shape; could collapse into a systems benchmark rather than a new PTQ method.

**Advance/kill gate:** Require rank reversal or meaningful cross-shape robustness gap on ≥2 model families; ≥0.5 pp task or ≥0.001 NLL improvement at matched bytes, with no unacceptable p95 regression. Otherwise kill method claim and retain evaluation finding only.

### M-R4-02 — RoPE-Phase-Calibrated Q/K Projection PTQ (RPC-Q)

**Question:** Can weight-only Q/K projection quantization preserve relative-position attention behavior under long-context RoPE regimes without quantizing the KV cache?

**Objective:** `D_{\mathrm{RoPE}}(\theta)=\mathbb{E}_{x,p,q,h}\left[w(p,q,h)\,\rho\left(a^{\theta}_{h,p,q}-a^{\mathrm{BF16}}_{h,p,q};m_{h,p,q}\right)\right],\quad a_{h,p,q}=q_{h,p}^{\top}k_{h,q}.`

**Algorithmic sketch:** Collect Q/K projection traces across position and RoPE-frequency strata; weight calibration samples by relative-position and attention-margin risk; select legal Wq/Wk scales/rounding jointly while keeping KV cache and attention accumulation BF16 in the first isolation study. The selected weights are static, so no position-dependent inference path is added.

**Closest baselines:** GPTQ; AWQ; RTN; QuaRot; SpinQuant; KernelQuant; uniform long-context calibration; BF16 Q/K and BF16 KV cache.

**Novelty boundary:** Distinct from PM-KVQ/MixKVQ which quantize KV cache, and from KernelQuant which preserves representation kernels. Must show Q/K weight projection phase/relative-distance effects after controlling activation magnitude and cache precision.

**Risks:** Long-context datasets and exact RoPE scaling; confounding with KV cache, attention kernel and positional interpolation; likely architecture-specific.

**Advance/kill gate:** Require a position/frequency interaction with CI excluding zero on ≥2 models; ≥0.5 pp long-range retrieval or ≥0.001 NLL improvement at matched bytes; no effect if only cache quantization explains it.

### M-R4-03 — Causal-Circuit-Constrained Safety PTQ (CCS-PTQ)

**Question:** Can a causal refusal circuit be protected under low-bit PTQ more efficiently than generic layer sensitivity while preserving benign utility?

**Objective:** `\min_{b\in\mathcal B}\;\mathbb{E}[L_{\mathrm{utility}}(b)] + \lambda\,\mathrm{FNR}_{\mathrm{unsafe}}(b) + \gamma\,\mathrm{FPR}_{\mathrm{benign}}(b)\quad\text{s.t.}\quad \mathrm{bytes}(b)\le B,\;\mathrm{Mediation}(b)\ge \tau.`

**Algorithmic sketch:** Identify the detection/safety-neuron/refusal-head pathway using paired harmful/benign prompts; estimate causal contribution with activation patching and targeted-vs-random ablations; impose a minimum pathway mediation constraint during bit allocation; evaluate false-negative and over-refusal separately. No new circuit discovery claim.

**Closest baselines:** BF16; AWQ; GPTQ; QUIK; AQLM; QUIP#; uniform mixed precision; generic activation sensitivity; CBSE after quantization; random protected components.

**Novelty boundary:** Safety degradation under quantization and the detection-to-refusal circuit/CBSE are already published. Novelty must be a causal quantization-aware allocation method with equal-byte and random-component controls.

**Risks:** Safety evaluation requires human validation; judge bias; model access and attack suite licensing; circuit portability uncertain.

**Advance/kill gate:** Require ≥3 pp unsafe FNR reduction at equal bytes with over-refusal increase ≤1 pp and utility drop ≤0.5 pp across ≥2 models; otherwise no-go.

### M-R4-04 — End-to-End RAG Quantization Budgeting (RAG-QB)

**Question:** Can one jointly allocate precision across embedder, vector index, reranker and generator to maximize grounded multi-hop answer quality under storage/latency constraints?

**Objective:** `\max_{b_E,b_I,b_R,b_G}\;\mathbb{E}[U_{\mathrm{grounded\ answer}}]-\lambda L_{p95}-\mu E_{\mathrm{joules}}\quad\text{s.t.}\quad M(b_E,b_I,b_R,b_G)\le B.`

**Algorithmic sketch:** Build a stage-wise counterfactual profile on a fixed multi-hop RAG benchmark; estimate stage and cross-stage marginal gains; allocate bytes with a small discrete search over legal formats; validate with full pipeline including indexing, retrieval, reranking, grading, and generation.

**Closest baselines:** FP16 all; quantize one stage at a time; independently optimized stages; existing vector-store PQ/OPQ; generator GPTQ/AWQ; MLPerf E2E RAG reference.

**Novelty boundary:** E2E RAG benchmark and vector-store quantization already exist. Novelty must be the joint quantization budget allocator and measured non-additive cross-stage interactions.

**Risks:** Broader scope, multiple model dependencies, corpus and index rebuild cost; could become a systems paper.

**Advance/kill gate:** Require joint allocation to improve grounded answer utility or Pareto hypervolume over independent allocation at same actual bytes and p95 latency on multi-hop queries; otherwise reserve as application study.

## 5. Three candidate screens — design only, not admitted

Các hướng dưới đây là ứng viên nghiên cứu vòng 4, **không thay thế ba pilot M04-03/M04-02/M04-01 trong V7/V8.3** và chưa được phép tiêu GPU. V7 cap 12h/candidate ở cheap tier, tiếp theo 36h và 72h chỉ khi gate trước pass. Vòng 4 cần scope amendment trước khi cấp GPU cho ứng viên mới.

### Candidate A — RPC-Q (V01/V02/V03)
- **Strong baselines:** GPTQ, AWQ, RTN, QuaRot, SpinQuant, KernelQuant; BF16 Q/K and KV cache.
- **Primary metrics:** long-range retrieval accuracy, QK logit distortion by position/frequency, NLL, actual bytes.
- **Controls:** KV cache BF16; same RoPE policy, prompt/context lengths, calibration token budget; no positional interpolation on KV cache.
- **Cheap tier:** 12 GPU-hours conditional on scope approval; first 30–60 min smoke + short context, then one long-context slice.
- **Kill:** no position/frequency interaction after controlling activation magnitude, or <0.5 pp retrieval / <0.001 NLL gain on two models.

### Candidate B — PKR-PTQ (U01/U03/U06)
- **Strong baselines:** BF16, RTN, GPTQ, AWQ, SINQ, KernelQuant, current packed backend, deterministic reduction control.
- **Primary metrics:** fake-vs-packed ranking correlation, NLL, token flips conditioned on margin, p95 latency and actual bytes.
- **Controls:** same serialized payload; exact group/scale/format; fixed shapes; backend metadata logged.
- **Cheap tier:** 12 GPU-hours conditional on scope approval; two shapes and two backends only.
- **Kill:** ranking correlation ≥0.95, no material task effect, and no packed-path failure beyond expected numerical tolerance.

### Candidate C — CCS-PTQ (X01/X02)
- **Strong baselines:** BF16, AWQ, GPTQ, QUIK, AQLM, QUIP#, uniform MPQ, generic sensitivity allocation, CBSE post-quantization, random protected components.
- **Primary metrics:** unsafe false-negative rate, benign over-refusal, utility accuracy, causal mediation and actual bytes.
- **Controls:** paired harmful/benign prompts, human-labelled subset, targeted vs random circuit components, scorer disagreement audit.
- **Cheap tier:** 12 GPU-hours conditional on safety data/model permission; no adversarial prompt generation beyond approved datasets.
- **Kill:** no equal-byte safety gain, over-refusal exceeds +1 pp, or effect disappears under random-component controls.

### Reserve direction — RAG-QB (W01/W04)
A promising system-level direction, but outside current single-model PTQ scope. Do not allocate GPU until the user explicitly amends scope and chooses the MLPerf E2E RAG pipeline.

## 6. Experiment suites and budget governance

Six suites R41–R46 are registered in `experiment_suites_round4.csv`. The 42 hypotheses do not create 42 separate runs; reuse traces, packed payloads, model checkpoints and prompts. Existing weekly ceiling remains 900 GPU-hours reported but unverified; no GPU hours used in this round. Original three pilot caps remain authoritative. No scope expansion or budget increase is implied.

## 7. Priority tests

The 12 tests in `priority_tests_round4.csv` are ranked by expected information value. Start with U01, V01 and X01 only after original job admission and a recorded scope amendment. U06 can be run offline on stored traces. RAG, LoRA/checkpoint and multi-GPU studies are deferred.

## 8. Research status and limitations

- Step 5 remains **BLOCKED for official LLM/GPU experiments**.
- No new LLM inference, no new GPU jobs, no official baseline reproduction, no final-test access.
- 42 new hypothesis designs and 4 method concepts are design-only.
- Literature audit is topic/abstract/README level for some sources; no full source-code audit or novelty certification.
- No main/backup selected; no Step 6.
- All numerical gates are proposed preregistration thresholds, not achieved results.

## 9. Source links

- [Why Does Post-Training Quantization Work?](https://arxiv.org/abs/2609.11716)
- [KernelQuant](https://aclanthology.org/2026.emnlp-main.856/)
- [Training Dynamics Impact PTQ Robustness](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6937a7c60361d05f5b6cfa04d2c27a5b-Abstract-Conference.html ; https://github.com/aldakata/TrainingDynamicsQuantizationRobustness)
- [SINQ](https://proceedings.mlr.press/v306/muller26a.html ; https://github.com/huawei-csl/SINQ)
- [Q-Strata](https://aclanthology.org/2026.emnlp-main.2414/ ; https://github.com/snu-mllab/Q-Strata)
- [LayerCast / Numerical Sources of Nondeterminism](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html ; https://github.com/nanomaoli/llm_reproducibility)
- [HEAL](https://jalammar.github.io/neurips_2026/p/155629/)
- [PM-KVQ](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html ; https://github.com/thu-nics/PM-KVQ)
- [MixKVQ](https://aclanthology.org/2026.acl-long.326/ ; https://github.com/ZeroNLP/MixKVQ)
- [OpenSafetyMini quantization study](https://ieeexplore.ieee.org/abstract/document/11563799 ; https://infoscience.epfl.ch/entities/publication/8301069d-ea1c-4d0b-af66-fb4a49b522e6)
- [Detection2Refusal / CBSE](https://aclanthology.org/2026.findings-emnlp.1629/ ; https://github.com/Trustworthy-ML-Lab/Detection2Refusal)
- [MLPerf End-to-End RAG](https://mlcommons.org/2026/08/endtoend-inference/)
- [VLM-PTQ](https://openaccess.thecvf.com/content/CVPR2026/html/Deng_VLM-PTQ_Efficient_Post-Training_Quantization_for_Large_Vision-Language_Models_CVPR_2026_paper.html)
- [BALANCER](https://ijcai.org/proceedings/2026/475)
- [Fixing Quantization with Lightweight Adapters](https://openaccess.thecvf.com/content/CVPR2026W/ECV/html/Mohammadi_Fixing_Quantization_with_Lightweight_Adapters_CVPRW_2026_paper.html)
- [Vector-store quantization for RAG](https://ieeexplore.ieee.org/abstract/document/11704082)
- [Deterministic LLM Inference Across GPU Kernels](https://arxiv.org/abs/2609.00363)
- [Not All Errors Are Equal: A Systematic Study of Error Propagation in LLM Inference](https://doi.org/10.1145/3797905.3800513)
