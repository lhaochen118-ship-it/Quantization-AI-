# 03 — Research Gaps & Novelty Audit

**Executive summary | V6 | 05/12/2026 | CONDITIONAL**

Đã khảo sát đối kháng 20 câu hỏi: 3 giới hạn được tác giả nêu trực tiếp, 7 câu hỏi xuất phát từ giới hạn/phạm vi thực nghiệm được báo cáo, 10 giả thuyết chưa kiểm chứng (xem thống kê CSV để đối chiếu). Không có gap nào được chứng minh là chưa từng có trên toàn bộ literature. 30 seed hypotheses được giữ nguyên ID và đánh giá lại. Chưa tạo ý tưởng phương pháp mới, chọn main candidate hay chạy GPU.

## 1. Phạm vi và thực thi
Đọc V5 README, prompt, state, output contract, dossier, protocol và hồ sơ tổng hợp Step 2. Tìm kiếm đối kháng theo geometry/cross-layer, on-policy/decision, recurrent-state, transfer, FP4 và deployment. Kiểm tra HTML chọn lọc của CASA, OnPTQ, Where Compression Hurts; mở PDF P043 và kiểm tra trang 1, 6 bằng ảnh, đọc trích đoạn §4.4–4.6. 12 nguồn mới ở mức xác minh khác nhau, 2 nguồn cũ mở lại. Không coi các abstract là full-text audit. Các hồ sơ V4/V5 được giữ nguyên; source_addendum là bổ sung, không sửa metadata lịch sử.

## 2. Phân loại bằng chứng
AUTHOR_LIMITATION: closest work tự nêu phạm vi hoặc limitation cụ thể, không có nghĩa mọi paper khác đều bỏ qua. REPORTED_LIMIT_SCOPE: kết quả hoặc phạm vi thực nghiệm cho thấy câu hỏi cần kiểm tra thêm; chưa xác nhận thiếu giải pháp. CONJECTURE: suy luận từ tài liệu, chưa có chứng cứ về tồn tại hay tính độc đáo của vấn đề. KEEP = giữ câu hỏi cho Step 4, không chọn phương pháp; SUPPORT_ONLY = tiêu chí triển khai/đối chứng, không đủ novelty độc lập. P1/P2/P3 là ưu tiên đọc và phản chứng định tính; không là điểm xác suất accept.

## 3. Phản chứng trọng yếu
CASA (N301, §6) khiến mọi tuyên bố cross-layer generic không còn đủ; OnPTQ (N302, Appendix E) khiến counterfactual calibration generic không còn đủ. N303 yêu cầu thêm đối chứng tăng granularity toàn cục; N304 yêu cầu kiểm tra sensitivity theo upstream plans. P043 nay có PDF: Table 4 cho thấy Block-32 rotation trung bình +1.17 điểm % MXFP4 và −0.45 điểm % NVFP4. Đây là kết quả tác giả, không phải đo của dự án. §4.6 nêu A4W6 chưa được đo. Không dùng hiệu ứng trung bình để suy ra mọi checkpoint.

## 4. Logic phản chứng và metric
Đối với geometry, đặt d_i = z(W + Δ_i) − z(W), d_ij tương tự. R_ij = d_ij − d_i − d_j đo phần dư joint ở cùng input. Phân biệt R_ij với 2⟨d_i,d_j⟩ trong norm bình phương, vốn tồn tại ngay khi R_ij=0. Đo trên centered logits hoặc KL và ghi rõ metric; dùng quantization directions thật. Đây là phép phân rã chẩn đoán quen thuộc, không phải theorem mới. Với allocation, regret = L(config) − min L(feasible config) trên không gian nhỏ enumerate được; so cùng bytes và số lượt evaluate, không nhầm rank toàn cục với regret.

Đối với decisions, định nghĩa consequence của hai action tại shared prefix bằng chênh lệch kỳ vọng utility của rollout với policy và horizon cố định. Dùng common seeds khi hợp lý, tách harmful/helpful flips, count toàn bộ teacher tokens; outcome labels chỉ dùng dev/eval, không dùng final test để chọn calibration. Với recurrent-state, tách teacher-forced và free-running; cùng write interval, actual bytes và residual memory; interaction contrast không tự chứng minh causal mechanism. Với FP4, định dạng và backend là yếu tố thực nghiệm, không suy luận speed từ fake quant.

## 5. Danh mục khoảng trống

### G03-01 | Tương tác phi cục bộ trong residual stream

Track A · A03/A04 · AUTHOR_LIMITATION · P1 · KEEP

**Closest work:** N301/P041/P010. CASA đã xét tương tác liền kề; P041 đã xét tangent vectors.

**Khoảng trống có điều kiện:** Tương tác xa hoặc bậc cao chưa được CASA xấp xỉ đầy đủ.

**Bằng chứng:** N301 §6 Limitation, §4.2; P041 §5.3.

**Ranh giới khác biệt:** Kiểm tra phần tương tác xa còn lại sau baseline CASA, không chỉ thêm cross-term.

**Điều kiện bác bỏ:** So sánh pairs xa/gần cùng độ lớn perturbation, exact joint logits vs additive; nếu xa không cải thiện dự báo held-out, dừng.

**Metric:** Sai số dự báo joint logits; regret tại cùng bytes.

### G03-02 | Ranh giới hiệu lực của linearization trên LLM INT2/3

Track A · A03 · REPORTED_LIMIT_SCOPE · P1 · KEEP

**Closest work:** P041/N301. P041 đã stress test INT2–4; CASA nêu proxy có thể lệch loss.

**Khoảng trống có điều kiện:** Chưa xác lập ranh giới có khả năng chuyển giữa họ LLM, quantizer và miền.

**Bằng chứng:** P041 §5.4, App G; N301 §6.

**Ranh giới khác biệt:** Phân biệt nonlinear remainder với lỗi do output metric; dự báo khi surrogate thất bại.

**Điều kiện bác bỏ:** So sánh exact isolated/joint, JVP và finite-difference theo bit; hold out architecture; nếu không dự báo tốt hơn bitwidth đơn thuần, dừng.

**Metric:** Relative remainder; held-out AUROC lỗi surrogate.

### G03-03 | Rank correlation và regret của cấu hình feasible

Track A · A04/A05 · REPORTED_LIMIT_SCOPE · P1 · KEEP

**Closest work:** P041/N301/N303. P041 đã cho thấy rank toàn cục không đảm bảo allocation; CASA dùng swap search.

**Khoảng trống có điều kiện:** Chưa có bằng chứng predictor chuyển sang cấu hình ngân sách chưa thấy với chi phí thấp.

**Bằng chứng:** P041 §5.6; N301 §4.2; N303 abstract.

**Ranh giới khác biệt:** Đặt target là regret ở vùng feasible, có đối chứng exact oracle nhỏ.

**Điều kiện bác bỏ:** Enumerate 6–8 module nhỏ theo budget; so scalar, vector, swap; nếu không giảm regret so exact-search cùng số lượt, dừng.

**Metric:** Regret so oracle, query count.

### G03-04 | Bảo vệ functional subspace so với tăng granularity toàn cục

Track A · A01/A02 · CONJECTURE · P1 · KEEP

**Closest work:** N303/N308/P002/P008. Subspace selection và directional effects đã nghiên cứu; global granularity là đối chứng mạnh.

**Khoảng trống có điều kiện:** Điều kiện mà sparse correction thực sự thắng tăng granularity vẫn cần kiểm nghiệm có giới hạn.

**Bằng chứng:** N303 abstract; N308 proceedings; V5 P002/P008.

**Ranh giới khác biệt:** Chỉ giữ nếu phát hiện predictor của regime thắng, không tuyên bố subspace mới.

**Điều kiện bác bỏ:** Matched total bytes, scale metadata và kernel legal; so global group size vs selected ranks/layers. Dừng nếu global luôn thắng trong phạm vi đã chọn.

**Metric:** Task success; ΔNLL; bytes.

### G03-05 | Chuyển transform qua miền dữ liệu

Track A · A06 · CONJECTURE · P2 · KEEP

**Closest work:** P001/P007/P013/N306/N307. Learnable transform, robust refinement và language calibration đã tồn tại.

**Khoảng trống có điều kiện:** Chưa kiểm tra có predictor cho thất bại khi chuyển transform sang miền chưa thấy.

**Bằng chứng:** V5 P001/P007/P013; N306/N307 abstracts.

**Ranh giới khác biệt:** Dự báo transport failure của cùng legal quantizer, không đề xuất rotation đơn thuần.

**Điều kiện bác bỏ:** Train calibrations theo domain; freeze rotation; held-out domain; so DRQ và random rotation. Dừng nếu domain variance không vượt seed variance.

**Metric:** Worst-domain ΔNLL; rank stability.

### G03-06 | Độ ổn định sensitivity khi budget hoặc upstream plan thay đổi

Track A · A04/E05 · CONJECTURE · P2 · KEEP

**Closest work:** N304/N301/N312. MixQuant đã marginalize upstream plans, scaling law đã dự đoán aggregate loss.

**Khoảng trống có điều kiện:** Chưa kiểm tra proxy rẻ hơn có thể dự báo plan-conditioned tail risk.

**Bằng chứng:** N304/N312 abstracts; N301 §4.

**Ranh giới khác biệt:** Không lặp adaptive allocation; kiểm định worst-case regret ngoài plan calibration.

**Điều kiện bác bỏ:** So MixQuant/independent score với held-out bit plans; cùng số calibration forward; dừng nếu lợi ích không tồn tại tại nhiều budgets.

**Metric:** Worst-decile regret; forward count.

### G03-07 | Hậu quả dài hạn hoặc stochastic của token flip

Track C · C01/C06 · AUTHOR_LIMITATION · P1 · KEEP

**Closest work:** N302/P014. OnPTQ đã dùng counterfactual branch và risk, OnQ đã dùng on-policy distillation.

**Khoảng trống có điều kiện:** Short greedy rollout có thể bỏ lỡ hậu quả dài hạn hoặc stochastic.

**Bằng chứng:** N302 Appendix E, D.5; V5 P014.

**Ranh giới khác biệt:** So khả năng dự báo branch outcome nhiều seed tại horizon dài với chi phí tương đương.

**Điều kiện bác bỏ:** Fix shared prefix, cùng competitor pairs; compare short greedy vs long stochastic oracle trên dev; test held-out; dừng nếu proxy không tốt hơn margin/short greedy.

**Metric:** Outcome-ranking Spearman; teacher tokens; task success.

### G03-08 | Chọn state theo hậu quả thay vì tối ưu boundary flip đơn thuần

Track C · C01/C06 · REPORTED_LIMIT_SCOPE · P1 · KEEP

**Closest work:** N302/P047/P049. OnPTQ đã ablate consequence vs mismatch; Appendix D.5 có consequence-only control.

**Khoảng trống có điều kiện:** Giảm flip trên fixed prefixes không đảm bảo cải thiện task success free-running.

**Bằng chứng:** N302 Appendix D.5 Table 9; §5.4.

**Ranh giới khác biệt:** Đánh giá utility thật của lựa chọn state ở same processed tokens, không lấy flip rate làm đích duy nhất.

**Điều kiện bác bỏ:** So consequence-only, full risk, uniform, margin; paired task evaluation; nếu gain chỉ ở fixed-prefix flip, không ở utility, dừng claim.

**Metric:** Paired accuracy gain; harmful/helpful flips.

### G03-09 | Sai quyết định tool-call và chuỗi hành động

Track C · C02 · CONJECTURE · P1 · KEEP

**Closest work:** N302/P048/P046. OnPTQ nghiên cứu multimodal, token inflation có agentic benchmark, P046 đo hành vi.

**Khoảng trống có điều kiện:** Chưa xác minh có estimator phân biệt lỗi cú pháp, chọn tool, argument và hậu quả thực thi.

**Bằng chứng:** N302 Appendix E; P048 proceedings abstract; V5 P046.

**Ranh giới khác biệt:** Public sandbox tool tasks, outcome semantics; không chỉ đo PPL hoặc JSON validity.

**Điều kiện bác bỏ:** Deterministic mock tool, same prompt/seed; force paired valid actions; compare margin/branch; dừng nếu outcome signal không dự báo hơn đơn giản.

**Metric:** Tool execution success; invalid args; end-task reward.

### G03-10 | Token inflation có thể dự đoán và khống chế tại cùng success

Track C · C03/C05 · CONJECTURE · P1 · KEEP

**Closest work:** P048/P014/N310. P048 đã đo CTIR và mitigation, QAT có tiềm năng; N310 đo latency theo workload.

**Khoảng trống có điều kiện:** Chưa xác minh predictor của inflation có thể generalize theo sampler và format.

**Bằng chứng:** P048 ACL abstract, V5 §4–7; N310 abstract.

**Ranh giới khác biệt:** Phân biệt extra useful reasoning với repetition; mục tiêu task latency không chỉ độ dài.

**Điều kiện bác bỏ:** Same max tokens, paired sampling, tính failures/truncation; so QAT/on-policy + decode controls; dừng nếu giảm token làm giảm success.

**Metric:** Success, CTIR, time-to-success distribution.

### G03-11 | Bảo toàn selective decisions dưới shift

Track C · C04 · CONJECTURE · P2 · KEEP

**Closest work:** N305/N306/P046. DPQ đã chọn calibration theo uncertainty target.

**Khoảng trống có điều kiện:** Chưa có chứng cứ transfer sang threshold mới hoặc domain không biết trước.

**Bằng chứng:** N305/N306 abstracts; V5 P046.

**Ranh giới khác biệt:** Chỉ kiểm tra selective risk ở threshold/domain held-out, không tuyên bố uncertainty calibration mới.

**Điều kiện bác bỏ:** Match calibration mixture/size, compare DPQ and uniform; threshold frozen vs shifted. Dừng nếu calibration baseline giải quyết được.

**Metric:** Risk-coverage AUC; ECE/Brier.

### G03-12 | Risk migration khi quantizer thay đổi

Track C · C05/C06 · REPORTED_LIMIT_SCOPE · P2 · KEEP

**Closest work:** N302/P014. OnPTQ đã refresh và đo migration, nhiều rounds không luôn tốt.

**Khoảng trống có điều kiện:** Chưa xác minh khi nào refresh nên dừng và cost-benefit có thể dự báo trước.

**Bằng chứng:** N302 §5.4 Table 4, Appendix D.4.

**Ranh giới khác biệt:** Kiểm tra dấu hiệu held-out drift và giá trị thêm của refresh, không lặp policy refresh.

**Điều kiện bác bỏ:** Compare fixed 1/2/5 rounds vs equal compute; dev-only early stopping; nếu stopping signal không tăng quality/cost, dừng.

**Metric:** Utility per teacher token, held-out task loss.

### G03-13 | Tail-risk retention khi rare updates tồn tại lâu

Track B · B01/B06 · CONJECTURE · P2 · KEEP

**Closest work:** P020/P019/P021/N309. Lifetime allocation, observability và small-update protection đã có.

**Khoảng trống có điều kiện:** Mean distortion chưa chứng minh bảo toàn rare but consequential updates xuyên task.

**Bằng chứng:** V5 P020 §3–4/P019 §2–5/P021 §2–3; N309 abstract.

**Ranh giới khác biệt:** Tách decay và event value, báo tail risk tại matched total memory.

**Điều kiện bác bỏ:** Synthetic rare retrieval + public long-context; compare lifetime/SR/LRB; dừng nếu rare failures không khác sau matching.

**Metric:** Recall theo horizon; p95 error; total bytes.

### G03-14 | Khi stochastic rounding có lợi hay hại

Track B · B05/B02 · REPORTED_LIMIT_SCOPE · P2 · KEEP

**Closest work:** P015/P021/N309. LoReS đã nêu SR không phổ quát và phân tích temporal correlation.

**Khoảng trống có điều kiện:** Chưa xác minh cheap regime predictor khi state writeback/decay thay đổi.

**Bằng chứng:** V5 P015 Table 6, §4.1–4.5; P021; N309 abstract.

**Ranh giới khác biệt:** Dự báo điều kiện SR vs RTN hiệu quả, không tuyên bố correlation là mới.

**Điều kiện bác bỏ:** Fixed write freq, actual bytes, paired seeds; sweep small decay toy rồi model; dừng nếu simple decay heuristic bằng proxy.

**Metric:** ΔNLL, variance, error covariance.

### G03-15 | Coupling KV/state trong free-running dài hạn

Track B · B03/B04 · REPORTED_LIMIT_SCOPE · P2 · KEEP

**Closest work:** P017/P020/P019. Joint KV/state và error feedback đã tồn tại; P017 có factorial.

**Khoảng trống có điều kiện:** P017 chủ yếu decode ngắn, joint GSM8K cell không đo theo V5; chưa có bằng chứng dài hạn.

**Bằng chứng:** V5 P017 §4,6–8; P020; P019.

**Ranh giới khác biệt:** Đo interaction thật trên fixed shared input và free-running riêng; không coi nonadditivity loss là causal.

**Điều kiện bác bỏ:** 2x2 factorial matched precision/metadata; paired prompts; nếu interaction nhỏ hoặc biến mất theo metric, loại coupling.

**Metric:** Interaction contrast CI; task success.

### G03-16 | Chi phí thực của bypass cho update nhỏ

Track B · B04 · CONJECTURE · P3 · KEEP

**Closest work:** P021/P019/P015/N309. Low-rank bypass, feedback và direction memory đều có.

**Khoảng trống có điều kiện:** Chưa xác minh memory/latency break-even khi factor buffers và writeback tính đủ.

**Bằng chứng:** V5 P021 Eq7, P019 Table1; N309 abstract.

**Ranh giới khác biệt:** Break-even thực tế, không tuyên bố low-rank error feedback mới.

**Điều kiện bác bỏ:** Compare LRB/EF/SR under identical total bytes and write freq; đo peak state + update latency sau khi có kernel.

**Metric:** Bytes, state-update latency, ΔNLL.

### G03-17 | Dự báo khi rotation đổi dấu lợi ích giữa FP4 formats

Track D · D02/A06 · REPORTED_LIMIT_SCOPE · P2 · KEEP

**Closest work:** P043/P042/P045/N307. P043 đã factorial formats/rotation; legal code/scale optimization đã có.

**Khoảng trống có điều kiện:** Chưa xác minh predictor dựa trên scale saturation cho model chưa thấy, không cần sweep lớn.

**Bằng chứng:** P043 §4.2,4.4–4.6 Tables4–5; V5 P042/P045.

**Ranh giới khác biệt:** Dự báo lựa chọn format-specific recipe, không lặp factorial hay tối ưu code/scale.

**Điều kiện bác bỏ:** Hold out model, compare best static recipe and equal-search-cost; dừng nếu simple format default ngang bằng.

**Metric:** Regret vs dev oracle; calibration cost.

### G03-18 | Trade-off tăng activation hay weight precision trước

Track D · D03 · AUTHOR_LIMITATION · P3 · SUPPORT_ONLY

**Closest work:** P043/P042/N310. P043 đo A6W4 và A6W6; format search rộng đã có.

**Khoảng trống có điều kiện:** Tác giả nêu chưa đo complementary A4W6.

**Bằng chứng:** P043 §4.6 p.9.

**Ranh giới khác biệt:** Kiểm tra missing cell ở same total actual memory/latency; coi là practical gap, không tự đủ paper.

**Điều kiện bác bỏ:** Compare A4W6 vs A6W4 ở legal backend; không so raw bits như cùng memory.

**Metric:** Accuracy/latency Pareto.

### G03-19 | Latency đến task success thay vì tokens/s

Track D · D01/D05 · CONJECTURE · P3 · SUPPORT_ONLY

**Closest work:** N310/N311/P048. Latency model và cost-aware allocator đã có; token inflation đã được báo cáo.

**Khoảng trống có điều kiện:** Chưa xác minh workload + generation length joint estimator chuyển được giữa model/quantizers.

**Bằng chứng:** N310/N311 docs/abstract; P048 proceedings.

**Ranh giới khác biệt:** Đánh giá task-level cost với real runtime, không tuyên bố latency-aware search mới.

**Điều kiện bác bỏ:** Benchmark real packed format; same workload and success threshold; nếu chỉ fake quant không claim latency.

**Metric:** TTFT, TPOT, p95 time-to-answer, success.

### G03-20 | Portable recipe với parity và chi phí backend

Track D · D06/D04 · CONJECTURE · P3 · SUPPORT_ONLY

**Closest work:** P043/P044/P042/N310. Hardware-constrained allocation, native FP4 and latency models tồn tại.

**Khoảng trống có điều kiện:** Khả năng chuyển recipe và serialized parity trên hai backend chưa kiểm tra trong dự án.

**Bằng chứng:** V5 P044/P042; P043 §4; N310 abstract.

**Ranh giới khác biệt:** Engineering gate, không đóng góp độc lập; energy chỉ khi có meter.

**Điều kiện bác bỏ:** Pin export/import, compare dequant logits, memory, runtime across supported backend; nếu thiếu GPU thì defer.

**Metric:** Parity tolerance; measured memory and latency.

## 6. Quyết định, blockers và next action
Không dùng directional error, cross-layer generic, counterfactual calibration, temporal correlation hay latency-aware allocation làm contribution độc lập. Giữ các câu hỏi hẹp G03-01/02/03/04 (geometry), G03-07/08/09/10 (decisions) để Step 4 xem xét; B và D là lựa chọn bổ trợ hoặc dự phòng, chưa có main/backup. 20 gap, 17 KEEP và 3 SUPPORT_ONLY. Danh mục hypothesis_disposition đánh dấu 30 seed; E-track chưa audit sâu nên DEFER.

Gate CONDITIONAL: đạt yêu cầu 15–25 gap và deliverables; không thể xác nhận tính duy nhất vì 10/20 là conjecture, nhiều nguồn mới mới đọc abstract, chưa kiểm toán code/appendix đầy đủ; P043 đã giải quyết lỗi truy cập PDF nhưng chưa đọc toàn bộ 18 trang. Các hạn chế V4/V5 còn tồn tại: 61 index-only, residency attribution, commit/license, GPU access. Không có chạy GPU, 0/2700 GPU-hours ceiling; chưa có reproduction. Không chạy Bước 4 khi chưa được user yêu cầu. Step 4 cần đọc sâu các đối thủ N301/N302/N303/N304/N305/N308 phù hợp với candidate, xác minh code/commit và bổ sung novelty search trước khi chốt pilot. User đã cho phép Step 3, không suy diễn thành phép thực hiện bước sau.

## 7. Deliverables
03_Research_Gaps.pdf và Markdown; novelty_matrix.csv (bản dữ liệu chuẩn); novelty_matrix.xlsx nếu xuất thành công; unsolved_problems.md; practical_problems.md; source_addendum.csv; prior_source_links.csv; hypothesis_disposition.csv; raw_evidence/access_log.md; state + archive/V5 + manifest.

## 8. Nguồn bổ sung và mở lại
- N301: CASA: Beyond Scalar Sensitivity — https://arxiv.org/html/2609.25916 — preprint v1; HTML sections 3,4,6, App C,D.
- N302: OnPTQ: Calibrate the Decisions That Change the Future — https://arxiv.org/html/2609.36828 — preprint v1; §4,5, Appendix D/E.
- N303: The Structure of Quantization Damage in LLMs — https://arxiv.org/abs/2609.01587 — preprint abstract.
- N304: MixQuant — https://arxiv.org/abs/2607.23047 — preprint abstract.
- N305: Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models — https://aclanthology.org/2026.findings-emnlp.670/ — Findings EMNLP abstract.
- N306: Multilinguality after Quantization — https://aclanthology.org/2026.findings-aacl.9/ — Findings AACL abstract.
- N307: HARP — https://aclanthology.org/2026.emnlp-main.1773/ — EMNLP proceedings abstract.
- N308: BALANCER — https://ijcai.org/proceedings/2026/475 — IJCAI proceedings excerpt.
- N309: When Quantization Breaks Memory — https://arxiv.org/abs/2609.04490 — preprint abstract.
- N310: The Price of Precision — https://arxiv.org/abs/2610.15629 — preprint abstract.
- N311: NVIDIA AutoQuantize — https://nvidia.github.io/Model-Optimizer/announcements/autoquantize.html — official documentation excerpt.
- N312: Scaling Laws for Mixed Quantization — https://aclanthology.org/2026.emnlp-main.142/ — EMNLP proceedings abstract.
- P043: MXFP4 for LLM Inference — https://arxiv.org/pdf/2611.32873 — PDF selected pages 1,6 visually verified; §4.4–4.6 text, Tables 4–5.
- P041: Where Compression Hurts — https://arxiv.org/html/2612.03270 — HTML abstract, §3, §5 headings, prior V5 notes.
