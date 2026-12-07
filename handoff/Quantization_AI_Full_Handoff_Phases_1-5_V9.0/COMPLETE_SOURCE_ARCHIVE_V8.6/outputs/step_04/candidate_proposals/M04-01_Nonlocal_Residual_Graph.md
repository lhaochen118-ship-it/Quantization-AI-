# M04-01 — Conditional Nonlocal Residual Graph (CNRG)

**Pilot 3 / I04-01** · G03-01/02/03/06 · hỗ trợ I04-02/03/04/08/11/33. Working label, chưa kiểm tra trùng tên. Điểm 82/100, novelty thấp–trung bình sau CoopQ. 

## Câu hỏi khoa học
Không hỏi liệu inter-layer interaction tồn tại; CASA và CoopQ đã làm. Hỏi phần sai số tương tác phi cục bộ phụ thuộc anchor plan có dự báo **feasible swap regret** sau các proxy hiện có ở cùng số forward hay không. Nếu không, kết quả âm tính có thể chỉ ra một giới hạn của graph modeling.

## Mô hình toán
Cho plan b, legal candidate toggles i, j, logits z_b(x) (center logits trên cùng vocabulary hoặc fixed projection); dùng exact forward với mọi codebook frozen trong bước đo. Định nghĩa d_i=z_(b+i)−z_b, r_ij=z_(b+i+j)−z_b−d_i−d_j. Nếu chỉ metric quadratic có interaction, r_ij=0 vẫn có 2 d_iᵀ G d_j. Do đó tách hai đại lượng: vector nonlinear residual r_ij và metric interference. G là Fisher categorical tại p_b hoặc identity trên centered logits, giữ fixed khi so proxy.

Với x_i∈{0,1} đại diện toggles, proxy z̃=z_b+Σ_i x_i d_i+Σ_(i,j)∈E x_i x_j r_ij. Loss surrogate = mean KL(p_ref || softmax(z̃)), có thể tính theo logits; hoặc quadratic weighted norm với linear term nếu quanh quantized anchor (không bỏ gradient). Actual validation L=mean token NLL on fixed teacher-forced sequences (also report KL separately; rank by same objective across competitors). Truncate graph; không mặc định sparsity đúng. Candidate budget B(b+x)≤Bmax là actual integer byte ledger; những toggle trùng module không được cùng chọn. Không kết luận r_ij causal với task success free-running.

Mệnh đề kiểm tra (đại số): nếu logits thật z=z̃+e và NLL gradient norm ≤√2, thì |L(z)−L(z̃)|≤√2 E||e||₂. Nếu tất cả feasible candidates có bound uniform ε thì argmin proxy có regret ≤2ε. Bound chỉ có ý nghĩa nếu uniform e được kiểm tra hoặc chứng minh; max sample không chứng minh uniform. KL khác soft-target cross-entropy bởi entropy constant ở fixed p_ref, không phải hard-label NLL. So riêng hai mục tiêu; Lipschitz tương tự cho gradient p−p_ref. Không claim bound này mới.

## Thuật toán
1. Fit GPTQ/RTN candidates cho 6–8 equal-size block actions; cache packed bytes, giữ code cố định khi đo. Tạo 2 anchor plans khác nhau ở cùng ngân sách.
2. Dùng 64 calibration chunks; đo d_i. Dùng 8–16 random-projected output dims hoặc low-rank PCA fit trên calibration để xếp cặp theo stability/uncertainty; không coi dot product là residual thật. Probe subset xa/gần stratified, fit residual; bootstrap qua chunks. Chọn cạnh theo |r|/noise và gain prediction, cap E=8/16. Probe held-out edges để ước tính phần chưa đo.
3. Tạo feasible swaps bằng byte knapsack, xếp hạng với z̃; lấy top K=4, kiểm tra true loss trên calibration candidate-select, accept chỉ nếu giảm; không dùng dev để accept. Re-anchor tối đa 2 lần trong cùng cap; mọi comparator có cùng số queries (cả profiling).
4. Validation độc lập: exact enum 6 blocks chọn 3 (20 plans); 8 blocks chọn 4 (70 plans nếu đủ cap, sampling otherwise; không gọi oracle nếu sample). Đo regret = L(chosen)−min_{legal} L. Hold out entire plans và prompt groups, budget khác, family thứ hai.

## Chi phí, đối chứng và phản ví dụ
L modules, K legal swaps, n cal tokens, m probed pairs, R anchors: forward cost O(R(1+L+m+K)·F(n)), storage O(n·d·(L+m)) projected; exact logits stream theo batch, không lưu full vocab cho mọi state. Nếu m→L² hoặc projection bỏ mất directions, method không rẻ. Compare scalar MCKP, CASA-style adjacent, CoopQ/SPQE (N401) sample pair interactions, MixQuant v2, exact isolated-logit sum, random edges, direct equal-query search, uniform group. Giữ riêng P041 CV vs LLM, TWLA activation vs weight. P044 deployment constraints audit pending; recent D2Quant nếu legal budget. Mandatory ablation: distance-only vs measured residual, scalar loss factorial vs vector contrast, nonlinear residual vs metric-only term, fixed vs recalibrated code.

Counterexample: z_b=0, d_i=d_j=1, z_ij=2. Quadratic loss gives interaction 2 nhưng r_ij=0: không có nonlinearity; graph residual vô ích. Ngược lại parity-like third-order r_ijk≠0, mọi pair zero, graph fail. Low-bit saturation hoặc random projection gây sign reversal.

## Gate
Cheap: r_ij vượt noise trên far pairs và cải thiện held-out proxy (≥10% normalized error reduction); nếu không dừng. Pilot: ≥15% normalized regret reduction vs tốt nhất của CASA/CoopQ/direct search cùng queries trên hai model và ≥2 budgets; nếu baseline regret≈0 dùng absolute ΔNLL (≥0.005 nats/token dev) thay ratio. CI positive hoặc inconclusive; no scale nếu không giữ signal ở family thứ hai. Không đủ code parity = BLOCKED. 120h screening ceiling, không thêm khi chưa qua gate.
## Ràng buộc chung
Đây là proposal chưa chạy. Không dùng test labels để chọn hyperparameter, teacher hoặc candidate. Dùng split/hash và model revision theo pilot_design.md; BF16 và RTN là sanity, không phải strong baseline duy nhất. Cùng quantized tensor mask, format, calibration tokens, cost cap và feasible bytes; so sánh chênh budget thực, không nội suy fractional layer. Chỉ báo speed khi có packed kernel chạy thật. Pin code/license trước chạy; báo rõ reproduction hay adaptation. Nếu baseline quan trọng không triển khai được, hạ claim hoặc BLOCKED, không thay bằng baseline yếu.
