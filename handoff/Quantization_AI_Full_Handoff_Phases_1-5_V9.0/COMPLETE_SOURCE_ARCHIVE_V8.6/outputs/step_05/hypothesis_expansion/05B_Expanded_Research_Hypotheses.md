# Bước 5 mở rộng — Research Hypotheses & Exploratory Experiments

Nguồn: nội dung trao đổi sau khi tạo V8, theo yêu cầu người dùng nghĩ ra nhiều giả thuyết có giá trị. Đây là phần bổ sung thiết kế nghiên cứu, không phải báo cáo thí nghiệm mới. V8 vẫn là nguồn bằng chứng gốc. Không cộng 34 + 80 thành 114 ý tưởng độc lập: danh mục mới có phần phát triển từ Bước 4, đối chứng và câu hỏi nghiên cứu mới. Chưa audit novelty đầy đủ từng giả thuyết. Không có thêm GPU-hours, không có LLM findings đã xác nhận. P0 = ưu tiên kiểm tra sớm; P1 = chạy khi đủ tiền đề; P2 = khám phá bổ sung. Các mã A01–H10 thuộc namespace Step05-expansion, không thay thế ID cũ.

Mục tiêu: hiểu cơ chế gây suy giảm, triệt tiêu và khuếch đại sai số; giải thích proxy error và task accuracy; dự báo chiến lược allocation; khai thác cấu trúc sai số mà không mặc định phải QAT. Ưu tiên hypothesis-driven research hơn chỉ tìm benchmark gain.

## Nhóm A — Bản chất và sự lan truyền sai số

| ID | Giả thuyết | Thực nghiệm kiểm chứng | Ưu tiên |
|---|---|---|---|
| A01 | Sai số giữa một số layer có tương quan âm, cho phép triệt tiêu lẫn nhau. | Quantize riêng từng layer và đồng thời từng cặp; so sánh phần dư tương tác. | P0 |
| A02 | Layer có sai số lớn chưa chắc gây tổn thất đầu ra lớn nếu sai số nằm trong hướng ít nhạy cảm. | Tạo nhiễu cùng norm nhưng khác hướng; đo output KL và NLL. | P0 |
| A03 | Sai số quantization có thể được các layer phía sau tự hiệu chỉnh. | Theo dõi nhiễu qua từng block; thay thế block phía sau bằng phép ánh xạ đối chứng. | P0 |
| A04 | Sai số phi cục bộ giữa layer cách xa có thể quan trọng hơn giữa layer liền kề. | So sánh adjacent graph, nonlocal graph và random graph cùng số cạnh. | P1 |
| A05 | Residual connections tạo vùng ổn định và vùng khuếch đại sai số khác nhau. | Tiêm nhiễu trước/sau residual addition; đo gain theo độ sâu. | P1 |
| A06 | Tương tác sai số phụ thuộc cấu hình quantization hiện tại, không cố định theo layer. | Đo interaction matrix tại nhiều W3/W4 anchors. | P0 |
| A07 | Có mức nhiễu mà xấp xỉ tuyến tính hoặc bậc hai mất khả năng dự báo đáng tin cậy. | Quét biên độ nhiễu và bit-width; đối chiếu Taylor prediction với loss thật. | P0 |
| A08 | LayerNorm/RMSNorm có thể giảm sai số radial nhưng giữ hoặc khuếch đại sai số theo hướng khác. | Tiêm nhiễu song song/vuông góc hidden state; đo trước/sau normalization. | P1 |
| A09 | Sai số làm thay đổi attention routing ở token có attention margin nhỏ. | Perturb Q/K cùng norm ở các margin khác nhau; đo attention ranking và output. | P1 |
| A10 | Một số suy giảm bắt nguồn từ tương tác bậc ba, không mô hình hóa đầy đủ bằng cặp layer. | Enumerate triple interventions; so sánh additive, pairwise và third-order models. | P1 |

## Nhóm B — Phân bổ bit và granularity

| ID | Giả thuyết | Thực nghiệm kiểm chứng | Ưu tiên |
|---|---|---|---|
| B01 | Global granularity thắng local precision ở một số miền ngân sách, nhưng không phải tất cả. | So sánh Pareto frontier tại bộ nhớ thực tế tương đương. | P0 |
| B02 | Độ tập trung quantization damage dự báo miền mà local allocation có lợi. | Đo Gini của layer recovery; dự báo lợi ích allocation trên model chưa thấy. | P0 |
| B03 | Ở cực thấp bit, nâng precision của scale có thể tốt hơn nâng precision của weight. | So sánh tại cùng số byte bổ sung. | P1 |
| B04 | Group size không đồng nhất có thể đạt chất lượng tương đương mixed-bit-width. | Mixed-group-size vs mixed-bit-width tại byte parity. | P0 |
| B05 | Lợi ích giảm dần khi liên tục nâng precision của một nhóm tham số. | Đo marginal return W2→W3→W4→W6. | P1 |
| B06 | Thứ hạng layer theo khả năng cứu vãn loss có thể đảo ngược khi global bit-width thay đổi. | Cross-budget sensitivity matrix và rank reversal analysis. | P0 |
| B07 | Low-rank correction hiệu quả hơn nâng bit nếu residual có phổ singular value tập trung. | Cùng byte budget, so sánh rank correction với nâng bit. | P1 |
| B08 | Grouping theo covariance activation tốt hơn grouping liền kề nếu permutation đủ rẻ. | Covariance grouping vs contiguous/random grouping, tính metadata. | P1 |
| B09 | Phân bổ bit theo chức năng tensor tốt hơn phân bổ cả layer. | Q/K/V/O, gate/up/down projection allocation vs layer-level allocation. | P1 |
| B10 | Cấu hình tối ưu có thể đổi đột ngột khi budget tăng ít do packed layout rời rạc. | Exact enumeration trên budget grid dày; đối chiếu nghiệm liên tục. | P1 |

## Nhóm C — Reasoning và AI Agent

| ID | Giả thuyết | Thực nghiệm kiểm chứng | Ưu tiên |
|---|---|---|---|
| C01 | Một phần decision flips do quantization thực sự có lợi cho task success. | Counterfactual rollout dense vs quantized actions; đo signed advantage. | P0 |
| C02 | Lợi ích SEA phụ thuộc tỷ lệ quyết định sai của dense teacher. | Phân tầng teacher competence; kiểm tra teacher mạnh/yếu cùng task difficulty. | P0 |
| C03 | Một số lỗi reasoning bắt nguồn từ quyết định không thể phục hồi thay vì tổng số token sai. | Can thiệp tại recoverable và irreversible states trong mock environment. | P0 |
| C04 | Quantization làm suy giảm khả năng tự sửa lỗi nhiều hơn khả năng tạo lời giải ban đầu. | Cùng lời giải sai cho BF16 và quantized model; đo correction rate. | P0 |
| C05 | Quantization có thể làm model tiếp tục reasoning dù đã tìm đúng đáp án. | Theo dõi first-correct state, stopping position và final correctness. | P1 |
| C06 | Reasoning dài hơn có thể do sai lệch stop-token probability, không chỉ task difficulty. | Intervention vào stop logits; kiểm soát độ dài, difficulty và sampling. | P1 |
| C07 | Semantic action agreement dự báo task success tốt hơn token agreement. | So sánh token mismatch, semantic mismatch và downstream utility cùng traces. | P0 |
| C08 | Low-margin high-consequence states quan trọng hơn high-entropy states nói chung. | Margin-only, entropy-only, consequence-only và kết hợp. | P0 |
| C09 | Signed advantage có thể đảo dấu khi đổi rollout horizon hoặc continuation policy. | Cùng branch, nhiều horizon và dense/quantized continuation. | P0 |
| C10 | Quantization tác động khác nhau đến lập kế hoạch nhiều bước và thực thi từng bước. | End-to-end agent vs oracle planner vs oracle executor. | P1 |

## Nhóm D — Calibration và generalization

| ID | Giả thuyết | Thực nghiệm kiểm chứng | Ưu tiên |
|---|---|---|---|
| D01 | Effective rank của activation covariance quan trọng hơn số calibration samples đơn thuần. | Cùng token budget, thay đổi effective rank; đo reconstruction gap và dev NLL. | P0 |
| D02 | Token calibration trùng lặp làm tăng độ tự tin sensitivity estimate nhưng không tăng generalization. | Duplicate-heavy vs deduplicated sets cùng token budget. | P1 |
| D03 | Calibration theo dense activations kém đại diện hơn khi bit-width giảm mạnh. | Dense-state vs quantized-state calibration tại W2/W3/W4. | P0 |
| D04 | Task-specific calibration có thể làm hại task khác do giảm activation diversity. | Quét general-domain/task-domain; đo worst-task và average performance. | P1 |
| D05 | Ít calibration samples hiếm có thể quyết định generalization ở low-bit. | Loại/bổ sung rare activation patterns; random removal control. | P0 |
| D06 | Sensitivity rank không ổn định giữa calibration splits dự báo overfitting của allocation. | Bootstrap calibration; rank stability và held-out regret. | P0 |
| D07 | Calibration ngắn có thể bỏ sót failure modes trong long-context inference. | Cùng tổng token, đổi số sequence và context length. | P1 |
| D08 | Synthetic calibration có thể thay real data nếu giữ được sensitive activation directions. | Synthetic vs real vs random, match covariance và subspace coverage. | P1 |
| D09 | Ngôn ngữ calibration tác động không đồng đều lên nhóm token và multilingual capability. | Cross-lingual calibration cùng token budget; kiểm soát tokenization/domain. | P2 |
| D10 | Độ tin cậy calibration objective phụ thuộc tỷ lệ activation độc lập/effective dimensionality. | Quét sample-to-rank ratio và Hessian damping; held-out reconstruction error. | P0 |

## Nhóm E — Hình học và tối ưu hóa

| ID | Giả thuyết | Thực nghiệm kiểm chứng | Ưu tiên |
|---|---|---|---|
| E01 | Hướng quantization residual quan trọng hơn độ lớn residual. | Nhiễu top/bottom singular subspaces cùng norm. | P0 |
| E02 | Quantization residual có cấu trúc low-rank khai thác được để sửa lỗi. | Residual spectrum; truncated SVD vs random correction vs bit upgrade. | P1 |
| E03 | Rotation có outlier statistics tương đương vẫn có thể có task accuracy khác nhau. | So sánh rotations cùng kurtosis, max magnitude và format. | P0 |
| E04 | Rotation tối ưu weight-only có thể không tối ưu weight-activation quantization. | Factorial weight rotation × activation rotation × precision. | P1 |
| E05 | Một số outliers mang thông tin quan trọng, phân tán chúng có thể giảm chất lượng. | Giữ, clipping hoặc rotation outliers cùng reconstruction budget. | P1 |
| E06 | Joint rounding hai tensor liên tiếp tốt hơn tối ưu từng tensor độc lập. | Joint vs independent rounding cùng optimization steps. | P1 |
| E07 | Residual bias có hệ thống gây hại hơn zero-mean noise cùng MSE. | Bias-preserving vs bias-corrected residual; downstream loss. | P0 |
| E08 | Tối ưu scale tại vùng quantization landscape nhạy cảm giảm sai số W2/W3. | Scale perturbation curves; adaptive vs uniform search cùng compute. | P1 |
| E09 | Biến đổi tương đương chức năng ở BF16 có thể có khả năng quantize rất khác nhau. | Function-preserving rescaling/rotation; xác minh dense equivalence. | P1 |
| E10 | Alignment giữa residual và downstream sensitivity dự báo lợi ích compensation. | Projected error; predictive power trên held-out layers/models. | P0 |

## Nhóm F — Kiến trúc và bộ nhớ trạng thái

| ID | Giả thuyết | Thực nghiệm kiểm chứng | Ưu tiên |
|---|---|---|---|
| F01 | Quantization damage phân bố khác nhau có hệ thống giữa attention và MLP. | Matched-budget module interventions trên nhiều architecture families. | P1 |
| F02 | Router quantization gây tổn thất hơn expert quantization cùng output perturbation khi routing margin nhỏ. | Quantize router và expert riêng; routing flip và task loss. | P1 |
| F03 | Expert ít được sử dụng chưa chắc ít quan trọng nếu chuyên xử lý rare tasks. | Frequency-based vs task-conditional expert sensitivity. | P2 |
| F04 | KV cache cũ không phải lúc nào cũng ít quan trọng hơn cache mới. | Giữ token cũ có future-read relevance cao; recency control cùng budget. | P1 |
| F05 | Sai số K và V ảnh hưởng khác nhau: attention routing và retrieved content. | Quantize K/V riêng; tách attention redistribution và value error. | P1 |
| F06 | Recurrent updates norm nhỏ có thể mang thông tin quan trọng trong tương lai. | Matched-norm updates khác readout alignment; delayed retrieval success. | P1 |
| F07 | State error tăng/giảm tùy tính ổn định của state transition. | State-error amplification theo Jacobian và horizon. | P1 |
| F08 | Stochastic rounding chỉ vượt deterministic rounding trong những miền bias–variance cụ thể. | Quét update frequency, transition gain và horizon với nhiều rounding seeds. | P2 |
| F09 | Weight quantization và KV/state quantization tương tác phi cộng tính. | Full factorial W-bit × cache-bit; joint vs summed separate degradation. | P1 |
| F10 | Phân bổ precision theo chức năng memory/reasoning của hybrid tốt hơn đồng nhất. | Matched-budget attention/recurrent/feed-forward allocations. | P2 |

## Nhóm G — Hardware và hiệu quả triển khai

| ID | Giả thuyết | Thực nghiệm kiểm chứng | Ưu tiên |
|---|---|---|---|
| G01 | Mixed-precision có thể giảm size nhưng tăng latency do kernel fragmentation. | Cùng batch/context, uniform vs heterogeneous layouts. | P1 |
| G02 | Scale, zero point và metadata có thể đổi thứ hạng hiệu quả phương pháp. | Theoretical bpw vs serialized bpw trên real checkpoints. | P0 |
| G03 | Group size tối ưu accuracy có thể khác group size tối ưu throughput. | Accuracy–latency–memory frontier theo group size. | P1 |
| G04 | Quantization có thể giúp decode nhanh nhưng không cải thiện tương ứng prefill. | Tách TTFT, prefill throughput, decode throughput. | P1 |
| G05 | Rotation cải thiện accuracy nhưng có thể giảm lợi ích inference do online transform. | Fuseable vs online rotation; tính transform latency. | P1 |
| G06 | Lợi ích MXFP4/NVFP4 phụ thuộc outlier distribution và scale precision từng tensor. | Matched transforms, legal format export, native kernels. | P1 |
| G07 | Average NLL tốt hơn không bảo đảm nhiều request thành công hơn cùng thời gian. | Successful tasks/hour cùng serving workload. | P1 |
| G08 | Budget weight vs KV cache tối ưu thay đổi theo context length và batch size. | Sweep workload cùng peak VRAM; Pareto frontier. | P1 |
| G09 | Offline quantization cost có thể được bù đắp tùy số request trong vòng đời model. | Calibration/quantization cost và inference savings theo workload. | P2 |
| G10 | Fake-quantization tốt có thể mất chất lượng sau export sang packed format thực tế. | So sánh logits, NLL, accuracy trước/sau serialization và kernel inference. | P0 |

## Nhóm H — Quy luật tổng quát và phương pháp đánh giá

| ID | Giả thuyết | Thực nghiệm kiểm chứng | Ưu tiên |
|---|---|---|---|
| H01 | Giảm prediction RMSE không đảm bảo giảm allocation regret. | Cùng candidate set, so sánh regression error và decision quality. | P0 |
| H02 | Xếp hạng gần optimum quan trọng hơn xếp hạng toàn bộ cấu hình. | Top-k ranking loss vs global RMSE/Spearman cùng profiling budget. | P0 |
| H03 | Không có một sensitivity metric tối ưu cho mọi language modeling, reasoning và agent tasks. | Cross-task allocation transfer; task-specific vs universal metrics. | P0 |
| H04 | Metric đơn giản có thể thắng metric phức tạp khi calibration sample size nhỏ. | Bias–variance curves theo sample size và estimator complexity. | P0 |
| H05 | Ranking giữa algorithms có thể không ổn định khi đổi calibration seed. | Nhiều seeds cùng model/task/budget; rank reversal probability. | P0 |
| H06 | Robustness predictor có thể generalize trong cùng architecture family nhưng không giữa families. | Leave-one-model-out và leave-one-family-out. | P1 |
| H07 | Degradation có thể xuất hiện ngưỡng theo bit-width thay vì suy giảm đều. | Dense budget sweep nhiều seeds; piecewise vs smooth models. | P1 |
| H08 | Quantization tác động tail-risk mạnh hơn average performance ở một số task distributions. | Worst-group, lower-tail utility, failure rates tại matched mean loss. | P1 |
| H09 | Method có thể thắng baseline do nhiều search opportunities hơn thay vì cơ chế tốt hơn. | Equal-forward, equal-wall-time và equal-candidate controls. | P0 |
| H10 | Có thể dự báo quantization robustness từ ít diagnostic measurements. | Fit development models; prediction regret trên architecture chưa thấy. | P1 |

## Cơ sở toán học và hướng phát triển

- A: $\widehat W=W+\Delta W$; $\Delta L\approx g^T\Delta W+\frac12\Delta W^T H\Delta W$. Khối Hessian ngoài đường chéo là tương tác bậc hai; Taylor có thể sai ở low-bit. Đối chứng norm, hướng, anchor, query count. Không coi phát hiện đơn thuần về propagation là novelty.
- B: marginal return $\eta(c,c')=(L(c)-L(c'))/(B(c')-B(c))$ với B là packed bytes thật và mẫu số dương. Allocation Phase Diagram: khảo sát chiến lược global granularity, local precision, scale và low-rank correction theo budget, damage concentration, geometry và architecture. Không giả định crossover tồn tại. Đối chứng Quantization Damage và BALANCER.
- C: phân rã agent theo hiểu yêu cầu, lập kế hoạch, chọn tool, tham số, đọc kết quả, tự sửa lỗi, outcome; oracle intervention để định vị lỗi. Signed utility phụ thuộc horizon/continuation và teacher competence. OnPTQ đã nghiên cứu consequence/counterfactual; chỉ kéo dài rollout không đủ novelty. Reasoning length inflation đã được nghiên cứu.
- D: coverage-driven calibration dạng $C(S)=\log\det(I+\lambda\sum_{x\in S}u_xu_x^T)$ với $u_x$ là activation chiếu lên sensitive subspace; D-optimality không mới. TASA đã nghiên cứu alignment/diversity. Kiểm soát token count, rank, independent samples và domain.
- E: local error $\|\Delta W X\|_F^2=\operatorname{Tr}(\Delta W XX^T\Delta W^T)$; downstream $\Delta z\approx J_l\Delta W_l x_l$. Downstream-Projected Quantization Error Compensation cần vượt local Hessian tại cùng chi phí. GPTQ/AWQ/SpinQuant đã có nền tảng liên quan.
- F: $h_t=f(h_{t-1},x_t)$; $e_t\approx J_te_{t-1}+\epsilon_t$; nếu $e_0=0$, $e_t\approx\sum_{k=1}^t(\prod_{j=k+1}^t J_j)\epsilon_k$ (thứ tự tích Jacobian theo thời gian từ phải sang trái). Kiểm chứng delayed readout và stability; KIVI đã xác lập khác biệt K/V granularity.
- G: effective throughput = successful tasks / elapsed time; compute per success = GPU-seconds / successes (không xác định nếu 0 success; ghi riêng). Đo native packed kernel, peak VRAM, TTFT, decode, prefill; fake quantization không đủ chứng minh speedup.
- H: giảm prediction error không đảm bảo giảm selection regret; kết quả CPU V8 chỉ là động cơ. Cần kiểm soát cùng query, wall time, candidate set và calibration seed.

## Top 15 hướng (điểm chủ quan, không phải xác suất accept)

| Rank | Hướng | ID | Điểm |
|---|---|---|---|
| 1 | Quantization error geometry | A02, E01, E10 | 95 |
| 2 | Global–local allocation phase diagram | B01, B02, B06 | 94 |
| 3 | Decision-oriented quantization search | H01, H02, H09 | 94 |
| 4 | Signed advantage & teacher competence | C01, C02, C09 | 93 |
| 5 | Quantization-induced recovery failure | C03, C04, C10 | 92 |
| 6 | Calibration effective-rank law | D01, D10 | 91 |
| 7 | Cross-layer error cancellation | A01, A03, A06 | 90 |
| 8 | Low-bit approximation breakdown | A07, A10 | 89 |
| 9 | Calibration sensitivity stability | D05, D06 | 89 |
| 10 | Joint weight–state quantization | F06, F07, F09 | 88 |
| 11 | Generalizable robustness prediction | H06, H07, H10 | 88 |
| 12 | Group-size vs bit-width allocation | B03, B04, B10 | 87 |
| 13 | Rotation residual geometry | E03, E04, E09 | 86 |
| 14 | Task-success-normalized efficiency | G07, G08 | 85 |
| 15 | Quantization statistical tail risk | H03, H05, H08 | 84 |

### Năm hướng đào sâu

1. **Decision-Oriented Quantization Search.** Với tập hợp cấu hình hợp lệ $\mathcal C$, $c^*=\arg\min_c L(c)$, $\hat c=\arg\min_c f_\theta(c)$, tối ưu $R(\theta)=L(\hat c)-L(c^*)$ thay vì chỉ MSE. Ưu tiên top-k ranking, local swap improvement, probability of improvement, uncertainty-guided profiling, equal-query search. So sánh CASA, CoopQ/SPQE, MixQuant, additive, random và greedy. Bác bỏ nếu không giảm held-out regret so với strongest equal-budget comparator. Chỉ gọi optimum trong tập đã enumerate, không tuyên bố global optimum nếu chưa chứng minh.
2. **Quantization Error Geometry.** Phân tích magnitude, direction, alignment, amplification, cancellation, nonlinearity. Bác bỏ nếu directional/downstream metrics không vượt local Hessian-based sensitivity khi kiểm soát norm và profiling cost. Đây là hướng cơ chế, không tự nhận novelty của geometry.
3. **Allocation Phase Diagram.** Tìm điều kiện global/local/low-rank/scale thắng tại exact packed byte parity, kiểm tra predictability trên held-out architecture. Nếu không thấy crossover, ghi nhận negative trong phạm vi khảo sát, không tiếp tục PGRE crossover method. Kiểm tra oracle subset và chi phí solver.
4. **Reasoning and Recovery Failure.** Tách understanding, planning, execution, verification, recovery, termination. Đối chứng task difficulty, teacher competence, decoding budget. Bác bỏ nếu không có suy giảm thành phần khác biệt, đủ lớn và ổn định. Không đồng nhất token mismatch với task failure.
5. **Calibration Effective-Rank Law.** Với eigenvalues $\lambda_i$, $p_i=\lambda_i/\sum_j\lambda_j$, $r_{eff}=\exp(-\sum_i p_i\log p_i)$. Khảo sát independent samples, effective rank, bit-width, Hessian error, redundancy, generalization gap. Đối chứng sample count/covariance coverage; bác bỏ nếu rank không dự báo được held-out improvement hoặc calibration stopping ở cùng budget.

Ba ưu tiên nghiên cứu nổi bật trong trao đổi: Decision-Oriented Quantization Search, Quantization Error Geometry, Quantization Allocation Phase Diagram. Thứ tự điểm trong bảng và thứ tự triển khai pilot không đồng nhất: bảng điểm là nhận định chủ quan, ưu tiên thực nghiệm dựa vào giá trị thông tin và khả năng tái sử dụng, không phải quyết định Step 6.

## 12 experiment suites (bản đồ dài hạn, không chạy tất cả ngay)

| ID | Suite | Giả thuyết |
|---|---|---|
| EX01 | Single-layer error interventions | A01–A03, E01, F01 |
| EX02 | Pairwise/triple-layer interventions | A04–A07, A10, H01 |
| EX03 | Perturbation direction and geometry | A08–A09, E01, E03, E07, E10 |
| EX04 | Exact packed-budget allocation | B01–B10, G02, H07 |
| EX05 | Calibration scaling and effective rank | D01–D10, H04–H05 |
| EX06 | Decision utility and counterfactual rollouts | C01–C03, C07–C09 |
| EX07 | Reasoning decomposition and recovery | C04–C06, C10 |
| EX08 | Rotation, rounding and residual compensation | E02–E10, G05–G06 |
| EX09 | Architecture-dependent sensitivity | F01–F03, F10, H06 |
| EX10 | KV cache and recurrent dynamics | F04–F09, G08 |
| EX11 | Real deployment benchmark | G01–G10 |
| EX12 | Proxy quality and cross-model generalization | H01–H10 |

EX04 tái sử dụng packed byte count, marginal return curves, rank stability, oracle regret, sensitivity distribution, phase diagram. Các suite dùng chung checkpoint/activation/rollout khi hợp lệ; không đếm kết quả phụ thuộc là độc lập.

## 15 phép kiểm tra đầu tiên

| Thứ tự | ID | Giả thuyết | Metric |
|---|---|---|---|
| 1 | H01 | Giảm prediction RMSE không đảm bảo giảm allocation regret. | Allocation regret |
| 2 | H02 | Xếp hạng gần optimum quan trọng hơn xếp hạng toàn bộ cấu hình. | Top-k regret |
| 3 | B01 | Global granularity thắng local precision ở một số miền ngân sách, nhưng không phải tất cả. | Matched-byte NLL |
| 4 | B02 | Độ tập trung quantization damage dự báo miền mà local allocation có lợi. | Held-out regret |
| 5 | C01 | Một phần decision flips do quantization thực sự có lợi cho task success. | Signed task utility |
| 6 | C02 | Lợi ích SEA phụ thuộc tỷ lệ quyết định sai của dense teacher. | Interaction effect |
| 7 | C09 | Signed advantage có thể đảo dấu khi đổi rollout horizon hoặc continuation policy. | Sign agreement |
| 8 | A02 | Layer có sai số lớn chưa chắc gây tổn thất đầu ra lớn nếu sai số nằm trong hướng ít nhạy cảm. | Output NLL/KL |
| 9 | E10 | Alignment giữa residual và downstream sensitivity dự báo lợi ích compensation. | Held-out prediction |
| 10 | A06 | Tương tác sai số phụ thuộc cấu hình quantization hiện tại, không cố định theo layer. | Cross-anchor regret |
| 11 | A07 | Có mức nhiễu mà xấp xỉ tuyến tính hoặc bậc hai mất khả năng dự báo đáng tin cậy. | Prediction error |
| 12 | D01 | Effective rank của activation covariance quan trọng hơn số calibration samples đơn thuần. | Held-out NLL |
| 13 | D06 | Sensitivity rank không ổn định giữa calibration splits dự báo overfitting của allocation. | Selection regret |
| 14 | C04 | Quantization làm suy giảm khả năng tự sửa lỗi nhiều hơn khả năng tạo lời giải ban đầu. | Correction success |
| 15 | H09 | Method có thể thắng baseline do nhiều search opportunities hơn thay vì cơ chế tốt hơn. | Equal-query regret |

## Ngân sách và gates

Giữ nguyên V7/V8: 30 accounts × 30h/tuần = 900h/tuần lý thuyết, 2700h/3 tuần, chưa xác minh. 180h shared baselines + 36h cheap falsification (12h/candidate) + 108h controlled pilots (36h/candidate) + 216h conditional expansion (72h/candidate) + 120h discovery + 60h prototype + 180h reserve = 900h. Không cộng thêm 80 giả thuyết vào GPU cap; chỉ dùng lại trace hoặc ngân sách được điều chuyển từ nhánh dừng, ghi decision log. Admission trước pilot; sử dụng gates cụ thể trong V7 `pilot_design.md`. Không mặc định 15 ưu tiên đều đã có GPU jobs. Không cấp GPU nếu quyền/quota/license chưa xác minh.

## Strong baselines cần đối chiếu

GPTQ, AWQ, RTN, AutoRound, SmoothQuant, QuaRot, SpinQuant, CASA, CoopQ/SPQE, MixQuant v2, The Structure of Quantization Damage, BALANCER, OnPTQ, DPQ, FragCal-DC, TASA, KIVI, KVQuant, STEPQuant, LoReS. Đây là danh sách đối chiếu theo phạm vi, không phải tất cả phải chạy trong mọi suite. Kiểm tra bản paper, code, license, SHA và tính công bằng trước khi admission. Các nguồn cũ nằm trong paper databases và source audits Step 1–4, Step 5 closest_baseline_admission.csv. Phần trao đổi mở rộng không có bibliography URL đầy đủ được lưu tại lượt đóng gói; không tự tạo citation/link không kiểm chứng. Cần audit bổ sung, nhất là TASA và các baseline mới được nhắc. Không gọi đây là literature review hoàn tất.

## Tiêu chuẩn khoa học

Mechanism + measurable prediction → cheap falsification → nếu có tín hiệu, strong controls → replication trên model/seed/dataset khác → scoped scientific finding → proposed method. Nếu không có tín hiệu, dừng/sửa giả thuyết và ghi nhận. Cùng model, dataset split, quantization scope và compute/bytes khi so sánh; kiểm soát confounds; simple và strongest comparator; định trước điều kiện bác bỏ; report negative/failure; exploratory khác confirmatory; không tune trên final test; không coi repeated measures trên cùng model là độc lập. Trước khi launch một test mới, định lượng effect threshold, sample unit, CI/multiple-testing plan và cap trong experiment registry. Các ngưỡng chưa được đặt riêng cho toàn bộ 80 giả thuyết; không giả vờ đã preregister hoàn chỉnh. Năm kiểu đóng góp kỳ vọng: scientific discovery, predictive theory, unified framework, novel algorithm, practical system. Không bảo đảm NeurIPS accept.

## Trạng thái

Chỉ bổ sung hypothesis design. Không có thí nghiệm mới, không có kết quả GPU, không có scientific discovery xác nhận. SEA mixed, PGRE inconclusive (0/18 exact byte match), CNRG negative cho proxy kiểm tra trong CPU diagnostic; giữ scope và limitations như V8. Step 5 BLOCKED; Step 6 chưa bắt đầu.
