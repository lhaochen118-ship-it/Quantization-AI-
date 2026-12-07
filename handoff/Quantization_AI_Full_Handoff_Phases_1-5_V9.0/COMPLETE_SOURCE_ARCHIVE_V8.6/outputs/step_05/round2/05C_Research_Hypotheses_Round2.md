# 05C — Step 5: Research hypotheses, vòng 2 (V8.2)

Ngày 06/12/2026 (GMT+7). Trạng thái BLOCKED; design + reanalysis CPU, không có LLM pilot mới.


## 1. Phạm vi và quyết định nghiên cứu

Vòng 2 của Step 5, tiếp nối V8.1. Mục tiêu: tăng chất lượng phép kiểm chứng, không chỉ tăng số lượng. 48 mục I01–N08 là giả thuyết có thể kiểm tra hoặc phép thử cơ chế sâu hơn của 80 mục cũ; 34 ý tưởng Step 4 cũng được giữ nguyên. Không cộng thành 162 phát minh độc lập. 12 P0, 28 P1, 8 P2. Mỗi mục có đối chứng, gate kỹ thuật và liên kết ID cũ; novelty chưa được xác nhận.

Đã đọc trực tiếp 3 file điều khiển, state, danh mục 80, pilot design, limitations, raw CSV và registry Step 4; xác minh 196 hash của manifest V8.1, không có mismatch. Không tuyên bố đọc lại từng paper/PDF lịch sử. Đã tìm và đối chiếu 16 hồ sơ nguồn, trong đó CoreQ chỉ có nguồn thứ cấp cần audit. Không clone/chạy repo, không có official LLM benchmark mới.

Đã chạy script phân tích lại dữ liệu CPU cũ; không train hay quantize thêm mô hình, không dùng GPU, không xem final test. Step 5 vẫn BLOCKED. Các ngưỡng 10%, 2 pp, 0.005 nats/token... là engineering screening thresholds dự kiến, không phải kết quả, power guarantee hoặc thay đổi gate V7.


## 2. Reanalysis: điểm nghẽn thật sự trong V8

CNRG: 6 mạng, mỗi mạng 20 cấu hình triple. Vector additive và vector pair cùng truy hồi đủ 3 cấu hình cal tốt nhất (top-3 recall 1.0), cal selection regret = 0 cho cả hai. Kendall tau trung bình 0.9807 và 0.9895; RMSE 0.00027026 và 0.00017734. Cal-oracle chọn bằng cal_actual cũng có dev regret 0.003926. Do đó, trong tập đã đo, proxy selection gap bằng 0, còn cal-to-dev gap chiếm toàn bộ regret của lựa chọn đó. Spearman cal/dev trung bình 0.7323. Top-3 dev oracle regret 0.001308 chỉ là hindsight diagnostic, KHÔNG là selector hợp lệ. Không suy ra rằng proxy vô ích ở LLM hay trên tập cấu hình lớn hơn.

PGRE: kiểm tra giao của tập actual bytes của global và non-global plans trên từng run. Giao rỗng ở cả 6 mạng (0 exact matches trong 768 rows). Không thể dùng các so sánh cũ để xác nhận equal-byte crossover. Cần tạo tập legal candidates có feasible intersection hoặc dùng Pareto dominance; không padding giả tạo để gọi equal useful bytes.

SEA: trong 16 candidates mỗi seed, Spearman giữa signed score (càng thấp càng tốt) và dev success lần lượt -0.911, -0.337, -0.832. Unsigned: -0.364, -0.222, -0.663. Signed ranking có tín hiệu nhưng không đảm bảo chọn được optimum; seed 23 yếu. Chỉ descriptive, candidates tương quan, n=3 seed, không có inference độc lập. Không dùng các kết quả này chọn hyperparameter trên dev. Reanalysis script và CSV nằm cùng thư mục.


## 3. Sáu hướng đào sâu toán học và thuật toán

Các khung toán học dưới đây là định nghĩa, đồng nhất thức hoặc xấp xỉ với assumptions ghi rõ, không phải proof novelty. Không chọn main/backup ở Bước 5.


### F1 · Transfer-limited allocation (I01–I04, L07)

Với tập legal C, gọi c_p là argmin proxy, c_cal là argmin Lcal, c* là argmin Ldev. R_dev(c_p) = [Ldev(c_p)-Ldev(c_cal)] + [Ldev(c_cal)-Ldev(c*)]. Đây là đồng nhất thức, số hạng đầu có thể âm; không phải bound. Ở V8 số hạng đầu bằng 0, số hạng sau = 0.003926 trung bình. Để định lượng generalization, định nghĩa e(c)=Ldev(c)-Lcal(c). Nếu sup_C |e(c)| ≤ ε thì R_dev(c_p) ≤ R_cal(c_p)+2ε. Bound thô; chỉ có giá trị với cùng objective và candidate set.

Phương pháp đề xuất: paired sequential racing trên delta loss giữa incumbent và candidate; thu thêm document khi CI chồng 0, không mở thêm probes nếu transfer gap chi phối. Estimate Var(L_a-L_b)=Var(L_a)+Var(L_b)-2Cov(L_a,L_b). Time-uniform confidence hoặc audit độc lập để tránh optional stopping. Kiểm tra trước trên frozen pools, rồi online same-query comparison. Nếu oracle cal gần dev optimum, quay lại CNRG; nếu adaptive racing không hơn CASA/direct search, dừng.


### F2 · Reachability-aware PTQ (J01, J02, J07)

Tại block, mô hình hóa Δy ≈ D u, với D chứa tác động của legal one-code moves (hoặc scale moves) và u bị ràng buộc rời rạc. Tập legal S là tập hữu hạn; span(D) chỉ là relaxation. Với residual target r, ||(I-P_D)r||² là lower bound cho min_{u∈S} ||r-Du||² trong mô hình tuyến tính, không đảm bảo đạt được. Tỷ lệ reachable η=||P_D r||²/||r||² (r≠0).

Thử nghiệm: exact enum block nhỏ, compare relaxed projected target, full target, interpolated target và GPTQ/CoreQ. Kiểm tra η dự báo hiệu quả repair ngoài Hessian rank, norm và saturation. CoreQ có vẻ đã nghiên cứu reachable mismatch (nguồn thứ cấp R216); đây là nhánh nguy cơ trùng cao, phải đọc primary/code trước. Dừng nếu đã có cùng mechanism hoặc η không generalize. Không gọi đây là theorem mới.


### F3 · Confidence-weighted signed utility (K02, K03, K04)

Đặt A(s,a)=E[R|s,a,π]-E[R|s,a_dense,π] dưới cùng continuation π. Paired rollout difference d_i∈[-1,1] với binary task reward. SE(mean)=s_d/√n nếu rollouts độc lập trong state; common random numbers giảm variance khi covariance dương. Sign không xác định khi interval chứa 0. Dùng score shrink toward zero hoặc allocate rollouts theo uncertainty.

So sánh signed, unsigned, OnPTQ-style, margin, confidence-shrinkage và adaptive temperature (TempQuant). Positive scalar temperature giữ nguyên argmax, nên greedy flips không được sửa chỉ bằng scaling. Tách greedy và sampled outcome; cùng teacher tokens, parser, branch support. Kill nếu gain dưới gate SEA hoặc chỉ do decoder repair. Không giả định mọi beneficial flip là kiến thức tốt hơn; label stochastic có thể nhiễu.


### F4 · Correlated verifier failure (K05)

Gọi E_g là generator sai, E_v là verifier chấp nhận sai trên candidate pool cố định. Đo P(E_v|E_g) và excess joint error P(E_g∩E_v)-P(E_g)P(E_v), nhưng phải conditioning task difficulty và pool. Factorial 2×2 dense/Q generator × dense/Q verifier cho phép kiểm tra difference-in-differences; oracle verifier là trần trên diagnostic.

Cần fixed candidate traces và separate fresh generation arm. Cùng verifier calls, compute, task difficulty, model-family controls. Nếu same-base co-failure tồn tại, tìm quantization configurations hoặc independent verifier giảm lỗi tương quan. Nếu independent verifier mạnh hơn chỉ vì accuracy tổng cao, match accuracy bằng subsampling/threshold; nếu interaction biến mất thì dừng.


### F5 · Task-sensitive calibration coverage (L01, L02, L04)

Raw effective rank không xác định hướng quan trọng. Với basis U orthonormal và activation x, t(x)=Uᵀx. Chọn U từ fit-only downstream Fisher/Jacobian sketch. Score leverage tᵀ(λI+Σ_{j∈S}t_jt_jᵀ)^{-1}t, hoặc logdet gain log(1+score), là tiêu chí D-optimal quen thuộc. Novelty nếu có phải là target-aware selection có hiệu quả hơn cùng-cost controls, không phải công thức.

Match token count, raw effective rank, domain mixture; compare TASA, AWQ, random, raw D-optimal and Fisher sketch. Đánh giá trên held-out family và splits; log extra backward/teacher cost. Kill nếu rank tổng hoặc random selection đủ tốt hoặc gains mất sau parity.


### F6 · Temporal acceptance & deployment (N01, M01–M03)

Với draft length k, số token draft chấp nhận A∈{0,…,k}, E[A]=Σ_{j=1}^k P(A≥j). Nếu acceptance bits iid xác suất p thì E[A]=Σ p^j, nhưng tương quan theo thời gian làm thay đổi tail. Công thức tail-sum là chuẩn, không mới. Với state RTN, Q(h+δ)=Q(h) khi update không vượt ranh giới cell; điều kiện thay đổi phụ thuộc vị trí h, scale và dynamic quantizer.

N01: compare actual streaks vs iid/marginal controls, predict latency under fixed target and real verifier. M01–M03: log state error autocorrelation và update-cell crossing; compare matched iid noise, full feedback, projected feedback at exact memory. Joint KV-state paper R208 đã có idempotence và EF, nên chỉ tiếp tục khi thêm dự báo/algorithm ngoài đó. Hai nhánh temporal có thể chia sẻ tư duy nhưng không trộn số liệu; deferred ngoài scope chính.


## 4. Danh mục 48 giả thuyết


### I — Search, transfer và statistical decisions


#### I01 — Oracle-transfer bottleneck (P0; S01)

Liên hệ V8.1: H01,H02,D06

**Giả thuyết:** Nếu calibration oracle đã chọn sai trên dev, cải thiện proxy không thể tự giải quyết selection gap bằng cách xấp xỉ oracle tốt hơn.

**Thử nghiệm:** Trên tập cấu hình hữu hạn, tính regret của proxy, cal-oracle và oracle dev; phân rã bằng paired documents; lặp nhiều splits.

**Đối chứng:** CNRG, CASA, CoopQ, direct search; cùng tập cấu hình và cal tokens.

**Gate/bác bỏ:** Cal-oracle regret chiếm ≥70% regret của proxy ở ít nhất 2 model/suite; bác bỏ ưu tiên transfer nếu oracle cal đạt near-optimal trong đa số split.


#### I02 — Paired swap covariance (P0; S01)

Liên hệ V8.1: H02,D06

**Giả thuyết:** Ước lượng chênh lệch loss của hai cấu hình trên cùng document giảm variance nhiều hơn dự báo loss tuyệt đối nếu lỗi per-document đồng biến.

**Thử nghiệm:** So sánh paired common documents với independent documents, bằng nhau tổng forward tokens; bootstrap document-level.

**Đối chứng:** Direct search, unpaired ranking, CASA-style local search.

**Gate/bác bỏ:** Giảm SE của swap delta ≥25% và giảm held-out regret ≥10%; dừng nếu chỉ giảm SE mà không cải thiện quyết định.


#### I03 — Search winner’s curse (P0; S01)

Liên hệ V8.1: H04,H05,H09

**Giả thuyết:** Khi số candidate tăng tại calibration budget cố định, selected loss có thể lạc quan hơn dù cal minimum giảm.

**Thử nghiệm:** Chia calibration thành fit/select/audit; lồng candidate sets 8/32/128, so với resampling split đúng tổng token.

**Đối chứng:** Direct search, successive halving, CASA.

**Gate/bác bỏ:** Audit-minus-select gap tăng theo log K; dừng nếu gap không tăng hoặc nested selection không giảm dev regret.


#### I04 — Near-tie abstention (P0; S01)

Liên hệ V8.1: H02,H09

**Giả thuyết:** Nếu confidence interval của swap chứa 0 thì không đổi cấu hình có thể tốt hơn luôn greedy swap.

**Thử nghiệm:** Thực hiện sequential paired CI, lấy thêm documents khi gần tie, so với forced greedy tại cùng token budget.

**Đối chứng:** Greedy, random search, racing; giữ candidate set.

**Gate/bác bỏ:** Giảm ≥15% số swap hại trên dev mà không giảm NLL quá 0.005; dừng nếu abstention chỉ trì hoãn mọi cải thiện.


#### I05 — Budget-local transfer (P1; S01)

Liên hệ V8.1: B06,H06

**Giả thuyết:** Thứ hạng swap từ ngân sách lân cận có thể hữu ích hơn sensitivity tuyệt đối từ chính model khác.

**Thử nghiệm:** Warm-start từ ngân sách liền kề và family khác, cùng profiling tokens; giữ budget holdout.

**Đối chứng:** MixQuant v2, cold-start, scalar rank.

**Gate/bác bỏ:** Giảm regret ≥10% so với warm-start mạnh nhất; bác bỏ nếu rank transfer không hơn random sau kiểm soát distance.


#### I06 — Proxy uncertainty decomposition (P1; S01)

Liên hệ V8.1: H04,D06

**Giả thuyết:** Tách uncertainty do sample và model misspecification giúp chọn nên thu thêm documents hay thêm pair probes.

**Thử nghiệm:** Factorial docs × probes, fit variance components trên training splits, chọn adaptive action.

**Đối chứng:** Uniform profiling, variance-only, random actions.

**Gate/bác bỏ:** Giảm ≥15% regret ở cùng forward cost trên held-out anchors; dừng nếu không hơn uniform.


#### I07 — Objective transport by density ratios (P1; S02)

Liên hệ V8.1: D03,D04

**Giả thuyết:** Reweight loss differences theo domain mixture mục tiêu có thể cứu ranking mà không cần quantize lại, nếu overlap đủ.

**Thử nghiệm:** Dùng domain labels biết trước và mixture dev đã định; compare importance weights clipped vs pooled; đo ESS.

**Đối chứng:** Task-specific PTQ, TASA, unweighted cal.

**Gate/bác bỏ:** Regret giảm ≥10% với ESS≥30% nominal; dừng nếu trọng số không ổn định hoặc target shift vượt support.


#### I08 — Set-valued allocation (P2; S01)

Liên hệ V8.1: H02,B10

**Giả thuyết:** Tập nhỏ cấu hình khó phân biệt trên cal có thể cung cấp robustness qua chọn theo workload thay vì một nghiệm duy nhất.

**Thử nghiệm:** Chọn top-k bằng uncertainty, chỉ dùng validation riêng cho workload selector; tính storage của mọi variant.

**Đối chứng:** Single best, top-k random, fixed mixed precision.

**Gate/bác bỏ:** Tăng worst-workload utility tại cùng tổng storage/time; dừng nếu phải giữ nhiều checkpoint không bù chi phí.


### J — Discrete geometry và khả năng phục hồi


#### J01 — Reachability ceiling (P0; S03)

Liên hệ V8.1: E01,E06

**Giả thuyết:** Mục tiêu phục hồi upstream damage có phần nằm ngoài span của legal rounding/scale changes; giảm phần không thể đạt có thể làm PTQ ổn định hơn.

**Thử nghiệm:** Tạo local linearized dictionary của feasible code moves, đo residual projection và exact discrete optimum trên block nhỏ.

**Đối chứng:** GPTQ, CoreQ, lookahead, AQLM; cùng codebook.

**Gate/bác bỏ:** Projected objective cải thiện held-out NLL ≥0.005 và không tăng legal bytes; dừng nếu reachable fraction không dự báo repair gain.


#### J02 — Discrete null-space repair (P1; S03)

Liên hệ V8.1: E06,A02

**Giả thuyết:** Có các code swaps giữ local output gần bất biến nhưng thay đổi downstream logits nhờ các hướng calibration không quan sát đủ.

**Thử nghiệm:** Tìm cặp legal moves trong approximate null space của Xcal, so với random swaps norm-matched; kiểm tra Xdev.

**Đối chứng:** GPTQ, QuIP, joint rounding.

**Gate/bác bỏ:** Tăng dev quality chỉ khi chọn qua independent cal subset; dừng nếu hiệu ứng chỉ trên fit hoặc moves không legal.


#### J03 — Lattice phase sensitivity (P1; S03)

Liên hệ V8.1: E08,B10

**Giả thuyết:** Thay đổi scale rất nhỏ có thể làm nhiều code crossings đồng thời; mật độ crossing có khả năng dự báo độ giòn của scale search.

**Thử nghiệm:** Quét scale quanh optimum, đếm crossing và đo regret, match weight distribution.

**Đối chứng:** AutoRound, OmniQuant, grid search.

**Gate/bác bỏ:** Crossing density dự báo held-out regret hơn clipping/MSE ≥10%; dừng nếu không thêm predictive value.


#### J04 — Scale–rounding noncommutativity (P1; S03)

Liên hệ V8.1: E06,E08

**Giả thuyết:** Thứ tự optimize scale và rounding có thể dẫn tới basin khác nhau dù cùng objective và số bước.

**Thử nghiệm:** Factorial alternating vs scale-first vs round-first; cùng init, budget và legal scale dtype.

**Đối chứng:** AutoRound, GPTQ, OmniQuant.

**Gate/bác bỏ:** ≥0.005 nats/token dev gain nhất quán ở 2 families; dừng nếu ordering effect biến mất sau equal convergence.


#### J05 — Common-mode logit nullspace (P0; S03)

Liên hệ V8.1: A02,E10

**Giả thuyết:** Một phần lớn downstream logit residual không có tác động softmax vì gần hướng all-ones; bỏ thành phần đó giúp sketch chính xác hơn tại cùng rank.

**Thử nghiệm:** So sánh centered logit sketch và raw sketch, cùng dimension; đối chiếu Fisher sketch.

**Đối chứng:** KL, Hessian/Fisher, random projection.

**Gate/bác bỏ:** Centered/Fisher-aware sketch giảm near-opt regret ≥10%; dừng nếu raw+mean subtraction đã tương đương hoặc không có common mode.


#### J06 — Quantized lattice asymmetry (P1; S03)

Liên hệ V8.1: E07

**Giả thuyết:** Số mức âm/dương không cân bằng có thể gây directional bias khi tensor bị lệch; zero-point optimization có giá trị khác clipping.

**Thử nghiệm:** Giữ bit và scale metadata cố định, so sánh symmetric/asymmetric legal grid; mean-shift matched control.

**Đối chứng:** RTN, GPTQ asymmetric, zero-point search.

**Gate/bác bỏ:** Bias component giải thích held-out gain ngoài MSE; dừng nếu zero-point không thắng clipping cùng budget.


#### J07 — Discrete curvature reliability (P1; S03)

Liên hệ V8.1: A07,A10

**Giả thuyết:** Hessian prediction có thể đúng với single-code move nhưng sai khi chuyển đồng thời nhiều code; trust radius theo số code crossing hữu ích hơn norm.

**Thử nghiệm:** So sánh Taylor remainder theo count và norm trên legal moves; hold out block.

**Đối chứng:** GPTQ, QuIP, trust-region search.

**Gate/bác bỏ:** Count-aware policy giảm rejected proposals ≥20% tại same-query regret; dừng nếu norm đủ giải thích.


#### J08 — Repair interference with tied weights (P1; S03)

Liên hệ V8.1: B09,E09

**Giả thuyết:** Một tied embedding/output matrix có hai chức năng; tối ưu một phía có thể gây damage phía kia mà không thể độc lập sửa khi vẫn giữ tie.

**Thử nghiệm:** Input-only, output-only, tied legal quantization; untie oracle chỉ diagnostic, tính đủ extra bytes.

**Đối chứng:** GPTQ, RTN, joint reconstruction.

**Gate/bác bỏ:** Joint objective cải thiện dev NLL/rare-token accuracy tại cùng bytes; dừng nếu tie không quan trọng hoặc hiệu ứng không tái lập.


### K — Reasoning, utility và causal intervention


#### K01 — Action equivalence under semantics (P1; S04)

Liên hệ V8.1: C07,C01

**Giả thuyết:** Các action tương đương theo trạng thái môi trường có thể có nhiều chuỗi token, và tổng xác suất của lớp action dự báo utility tốt hơn argmax token.

**Thử nghiệm:** Mock DSL với aliases và paraphrases, exact parser, enumerate bounded alternatives; same generated tokens.

**Đối chứng:** OnPTQ, semantic reward, token KL, grammar masking.

**Gate/bác bỏ:** Class-mass score cải thiện held-out action regret ≥10%; dừng nếu parser coverage thấp hoặc grammar-only đạt ngang.


#### K02 — Utility-label identifiability (P0; S04)

Liên hệ V8.1: C09,C02

**Giả thuyết:** Signed utility có thể sai dấu do estimator noise; confidence-aware shrinkage giảm chọn nhầm harmful flip hơn score thô.

**Thử nghiệm:** Repeated rollouts với common random numbers, held-out continuation policies, shrink toward zero.

**Đối chứng:** SEA signed, unsigned, OnPTQ, margin.

**Gate/bác bỏ:** Giảm harmful accepted flips ≥10% mà giữ beneficial retention trong 5 pp; dừng nếu gains biến mất cùng teacher-token cap.


#### K03 — Decoder separability (P0; S04)

Liên hệ V8.1: C05,C06,C08

**Giả thuyết:** Một phần damage là thay đổi calibration của logits có thể sửa bằng temperature/top-p; phần rank distortion không thể sửa bằng positive scalar temperature.

**Thử nghiệm:** Dense vs quantized, global temperature, TempQuant, rank-aware PTQ; greedy riêng và stochastic riêng.

**Đối chứng:** TempQuant, OnPTQ, KL PTQ.

**Gate/bác bỏ:** Sau adaptive temperature vẫn có utility gap ≥2 pp có thể giảm bằng legal PTQ; nếu không, dừng nhánh PTQ phức tạp.


#### K04 — Counterfactual occupancy interaction (P1; S04)

Liên hệ V8.1: C03,C09,D03

**Giả thuyết:** Đánh giá dense prefix có thể đánh giá sai consequential states do occupancy khác nhau; utility có thể không transport từ teacher sang quantized trajectory.

**Thử nghiệm:** Cross-over dense/quantized prefix × continuation, shared state support và reweighting; tách unsupported states.

**Đối chứng:** OnPTQ, on-policy distillation, occupancy replay M04-04.

**Gate/bác bỏ:** Interaction đủ lớn ≥2 pp utility và state coverage hợp lệ; dừng nếu on-policy baseline giải thích hết.


#### K05 — Verifier co-failure (P0; S05)

Liên hệ V8.1: C04,C10

**Giả thuyết:** Quantized generator và verifier cùng base model có thể chia sẻ lỗi, khiến self-verification không hiệu quả dù standalone verifier accuracy tốt.

**Thử nghiệm:** 2×2 dense/Q generator × dense/Q verifier; independent verifier và oracle control, fixed candidate traces.

**Đối chứng:** Dense verifier, independent verifier, no-verification.

**Gate/bác bỏ:** Excess joint false acceptance ≥5 pp sau match accuracy; dừng nếu joint error bằng conditional independence.


#### K06 — Prompt invariance erosion (P1; S05)

Liên hệ V8.1: H08,C10

**Giả thuyết:** Quantization có thể làm tăng variance giữa prompts tương đương ngữ nghĩa ngay cả khi trung bình accuracy giữ nguyên.

**Thử nghiệm:** Tạo paraphrase families trước split; paired same task; mixed-effects model và canonical prompt control.

**Đối chứng:** Dense, GPTQ, AWQ, temperature.

**Gate/bác bỏ:** Within-task disagreement tăng ≥5 pp và method giảm được ≥20% excess; dừng nếu dense variability giải thích hết.


#### K07 — In-context update fragility (P1; S05)

Liên hệ V8.1: C10,D07

**Giả thuyết:** Quantization có thể bảo toàn zero-shot task nhưng giảm lợi ích từ demonstration mới vì phá vỡ context-dependent mapping.

**Thử nghiệm:** Random label remapping, same tasks 0/1/4-shot; permutation/order controls và matched context.

**Đối chứng:** Dense, GPTQ, AWQ, random-label control.

**Gate/bác bỏ:** Difference-in-differences của few-shot gain ≥3 pp; dừng nếu baseline dense không học hoặc effect chỉ do length.


#### K08 — Numeric carry sensitivity (P2; S05)

Liên hệ V8.1: C03,C10

**Giả thuyết:** Sai số ở bước carry/borrow có thể gây failure disproportionate so với digit token MSE vì lỗi lan qua chuỗi tính toán.

**Thử nghiệm:** Synthetic arithmetic stratified carry positions; oracle carry intervention và no-carry length matched.

**Đối chứng:** Dense, GPTQ, tokenizer-aware control.

**Gate/bác bỏ:** Carry-specific excess failure ≥3 pp và repair cứu ≥20% excess; dừng nếu tokenization/difficulty giải thích hết.


### L — Calibration design và generalization


#### L01 — Target-sensitive leverage (P0; S02)

Liên hệ V8.1: D01,D10

**Giả thuyết:** Hai calibration sets cùng effective rank có thể khác coverage của hướng quyết định; weighted leverage hữu ích hơn rank tổng.

**Thử nghiệm:** Match rank và token count, select via downstream Fisher sketch tính trên fit only; held-out domains.

**Đối chứng:** TASA, random, D-optimal raw activations.

**Gate/bác bỏ:** Giảm NLL ≥0.005 hoặc regret ≥10% so strongest same-cost baseline; dừng nếu chỉ rank đủ.


#### L02 — Residual-dependent calibration (P1; S02)

Liên hệ V8.1: D05,E10

**Giả thuyết:** Mẫu quan trọng phụ thuộc vào quantizer đã chọn, không chỉ activation độc lập: residual X có thể thay đổi thứ hạng sample.

**Thử nghiệm:** Select same tokens using residual from RTN vs GPTQ vs target quantizer; cross-quantizer matrix.

**Đối chứng:** AWQ, TASA, activation-only, random.

**Gate/bác bỏ:** Target-matched selection cải thiện ≥10% regret; dừng nếu transfer across quantizers không khác self.


#### L03 — Calibration task mixing nonconvexity (P1; S02)

Liên hệ V8.1: D04,H03

**Giả thuyết:** Mức loss của mô hình sau tái-quantize trên hỗn hợp domains có thể không bằng nội suy hai nghiệm riêng; interior optimum đáng kiểm tra.

**Thử nghiệm:** Quét mixture 0,.25,.5,.75,1; giữ selection set, đo per-domain regret và fit convex envelope.

**Đối chứng:** TASA, task-specific, uniform.

**Gate/bác bỏ:** Mixture interior giảm worst-domain regret ≥10% so endpoints; dừng nếu best endpoint luôn thắng.


#### L04 — Local curvature sample instability (P1; S02)

Liên hệ V8.1: D10,H04

**Giả thuyết:** Hessian damping tốt nhất phụ thuộc vào split instability theo spectral bands hơn condition number tổng.

**Thử nghiệm:** Bootstrap eigenspace stability, compare global damping với band-wise damping; same compute.

**Đối chứng:** GPTQ damping sweep, shrinkage covariance.

**Gate/bác bỏ:** Giảm held-out reconstruction ≥10% và NLL không xấu; dừng nếu global shrinkage đủ.


#### L05 — Leave-template-out calibration (P0; S02)

Liên hệ V8.1: D02,D05

**Giả thuyết:** Random document split có thể đánh giá quá lạc quan khi template lặp; holdout template chặt hơn có thể chọn PTQ khác.

**Thử nghiệm:** Near-duplicate clusters, compare split by template vs random with same counts; no final test.

**Đối chứng:** Dedup, grouped CV, ordinary CV.

**Gate/bác bỏ:** Random-vs-grouped selection gap ≥0.005 nats hoặc 2 pp; dừng nếu grouping không thay đổi selection.


#### L06 — Bounded distribution robustness (P1; S02)

Liên hệ V8.1: D04,H08

**Giả thuyết:** Minimax over plausible domain mixtures có thể bảo toàn worst-domain quality mà mean không giảm nhiều.

**Thử nghiệm:** Define mixture polytope before data; optimize worst weighted delta; compare CVaR and mean.

**Đối chứng:** MixQuant, task mixing, worst-group baseline.

**Gate/bác bỏ:** Worst-domain NLL gain ≥0.005, mean degradation ≤0.002; dừng nếu cost-adjusted frontier không hơn simple mixing.


#### L07 — Calibration stopping via paired precision (P0; S01)

Liên hệ V8.1: D01,D10

**Giả thuyết:** Dừng khi CI của quyết định allocation đã hẹp có thể tiết kiệm tokens hơn dừng theo Hessian convergence.

**Thử nghiệm:** Sequential batch acquisition on documents, predeclared time-uniform bound or independent audit; holdout.

**Đối chứng:** Fixed 128 samples, rank criterion, standard successive halving.

**Gate/bác bỏ:** Giảm ≥25% profiling tokens tại regret noninferiority 0.005 nats; dừng nếu budget không giảm hoặc coverage fail.


#### L08 — Sparse tail observability (P2; S02)

Liên hệ V8.1: D05,H08

**Giả thuyết:** Rare activation cluster không quan sát trong calibration có thể được dự báo qua held-out residual tail coverage estimator thay vì frequency alone.

**Thử nghiệm:** Hold out known cluster family; compare coverage score vs observed frequency; simulate support violation separately.

**Đối chứng:** TASA, random, outlier sample selection.

**Gate/bác bỏ:** Forecast tail NLL beyond frequency with ≥10% error reduction; dừng nếu unknown support không identifiable; không claim guarantee.


### M — KV cache và recurrent-state dynamics


#### M01 — State lattice hysteresis (P1; S06)

Liên hệ V8.1: F07,F08

**Giả thuyết:** RTN recurrent state có vùng không đổi code; small persistent updates có thể mất hoàn toàn dù noise variance thấp, còn update lớn vượt cell.

**Thử nghiệm:** Sweep update/step ratio in scalar and Gated DeltaNet traces; matched iid noise and error feedback.

**Đối chứng:** Joint KV-state study, STEPQuant, LoReS, RTN.

**Gate/bác bỏ:** Hysteresis predicts delayed read error beyond variance ≥10%; dừng nếu native update distribution không vào regime này.


#### M02 — Readout-weighted error feedback (P1; S06)

Liên hệ V8.1: F06,F07

**Giả thuyết:** Feedback residual toàn state tốn memory; low-rank projection theo future-read distribution có thể hiệu quả hơn norm-based at same bytes.

**Thử nghiệm:** Simulated delayed retrieval, compare full EF (upper bound), rank-r readout EF, SVD EF, random EF, all counted.

**Đối chứng:** Joint KV-state paper, STEPQuant, LoReS.

**Gate/bác bỏ:** Gain ≥2 pp retrieval/reasoning at same total state+EF bytes; dừng nếu full EF or higher bits wins frontier.


#### M03 — Temporal correlation of code errors (P1; S06)

Liên hệ V8.1: F07,F08

**Giả thuyết:** Sai số có autocorrelation do re-quantization; covariance theo lag dự báo cumulative read damage tốt hơn white noise.

**Thử nghiệm:** Log e_t under fixed token trajectory, shuffle residual across time within magnitude strata, compare readout.

**Đối chứng:** Noise-matched RTN, joint KV-state study.

**Gate/bác bỏ:** Temporal model giảm held-out read error prediction ≥10%; dừng nếu shuffled error gives same damage.


#### M04 — Attention value cancellation (P1; S06)

Liên hệ V8.1: F05,F04

**Giả thuyết:** Bound theo tổng weighted value error norms có thể quá lỏng nếu value residual triệt tiêu; tighter statistical sketch có thể giảm fallback rate.

**Thử nghiệm:** Compute exact head error on frozen traces and deterministic bound; compare vector sketch; preserve guarantee distinction.

**Đối chứng:** KVQuant, runtime-certified attention, KIVI.

**Gate/bác bỏ:** Giảm fallback ≥20% ở cùng empirically observed head error; no deterministic guarantee unless bound proven; dừng nếu bound violation.


#### M05 — Shared-prefix cache path dependence (P1; S06)

Liên hệ V8.1: F04,G10

**Giả thuyết:** Cùng chuỗi token có thể tạo cache khác nếu chunking/requantization history khác, làm reuse không tương đương.

**Thử nghiệm:** Encode same prefixes as one chunk vs repeated extension/paging; freeze backend, compare K/V/logit and outcome.

**Đối chứng:** Native cache, no-requantize, BF16, KVQuant.

**Gate/bác bỏ:** Path effect exceeds BF16 numerical floor and impacts task ≥2 pp; dừng nếu cache codes identical.


#### M06 — State refresh value (P2; S06)

Liên hệ V8.1: F07,G08

**Giả thuyết:** Periodic state refresh có thể không tối ưu; refresh triggered by measurable update/read disagreement could save recomputation.

**Thử nghiệm:** Replay prefix from stored tokens on bounded checkpoints; equal total bytes and recompute tokens, compare periodic.

**Đối chứng:** RTN, error feedback, periodic refresh, higher bit.

**Gate/bác bỏ:** ≥20% less refresh compute at matched dev loss; dừng nếu state recompute dominates or oracle trigger only.


#### M07 — Joint noise cancellation in attention (P1; S06)

Liên hệ V8.1: F09,A01

**Giả thuyết:** K error và V error có thể có signed interaction qua softmax reweighting; matching independent MSE bỏ qua interaction.

**Thử nghiệm:** Freeze Q and tokens; 2×2 K/V quantization plus shuffled residual control; measure exact Δ attention output.

**Đối chứng:** KIVI, KVQuant, joint KV/state paper.

**Gate/bác bỏ:** Signed interaction predicts joint quality beyond independent terms ≥10%; dừng nếu interaction negligible under legal formats.


#### M08 — Read horizon mismatch (P2; S06)

Liên hệ V8.1: F04,F06

**Giả thuyết:** Calibration ngắn có thể ưu tiên cache entries có immediate reads, trong khi delayed retrieval cần khác policy even same recency.

**Thử nghiệm:** Synthetic delayed query with matched age and attention mass; learn from short vs long horizons; no future info at runtime.

**Đối chứng:** Recency, attention-score cache selection, KVQuant.

**Gate/bác bỏ:** Causal selector improves long-horizon retrieval ≥2 pp without short-task loss; dừng nếu oracle-only gain.


### N — Composition và triển khai thực tế


#### N01 — Speculation burst correlation (P1; S07)

Liên hệ V8.1: G04,G07,C08

**Giả thuyết:** Draft acceptance có serial correlation: cùng mean acceptance nhưng phân bố streak lengths khác dẫn tới throughput khác.

**Thử nghiệm:** Log exact greedy/stochastic verification sequences; shuffle accepted bits preserving marginal; measure E[length], wall time.

**Đối chứng:** ML-SpecQD, SpecMQuant, acceptance theory.

**Gate/bác bỏ:** Lag-aware model giảm throughput prediction error ≥10% and selects better config; dừng nếu iid approximation suffices.


#### N02 — Draft-target error covariance (P1; S07)

Liên hệ V8.1: G07,E01

**Giả thuyết:** Quantizing draft and target independently can preserve same average NLL yet change agreement depending on correlated error directions.

**Thử nghiệm:** Cross same-base quantizers/rotations and separate targets; keep target distribution fixed per comparison; compare acceptance and verified output.

**Đối chứng:** ML-SpecQD, SpecQuant, exact speculative decoder.

**Gate/bác bỏ:** Acceptance/time improves ≥10% vs matched-cost draft with no target fidelity change; dừng nếu stronger draft or TV fully explains.


#### N03 — Adapter merge commutator (P1; S07)

Liên hệ V8.1: E09,B07

**Giả thuyết:** Q(W+Δ)-[Q(W)+Δ] may exceed task tolerance even for small low-rank Δ because code boundaries and scale changes are discontinuous.

**Thử nghiệm:** Compare merge-then-quantize and quantize-then-adapt inference, same effective bytes, fixed adapter; include LoftQ/QLoRA if applicable.

**Đối chứng:** LoftQ, QLoRA, GPTQ; no free FP adapter.

**Gate/bác bỏ:** Boundary crossing predicts commutator damage ≥10% beyond norm; dừng nếu unmerged cost-adjusted baseline dominates.


#### N04 — Multi-adapter robustness (P2; S07)

Liên hệ V8.1: D04,E10

**Giả thuyết:** Base quantizer chosen for one adapter may not generalize to others; adapter-conditioned sensitivity basis could optimize shared checkpoint.

**Thử nghiệm:** Train-free fixed adapter bank, hold out adapter family; same shared bytes + all adapter metadata.

**Đối chứng:** LoftQ, QLoRA, pooled calibration, per-adapter oracle.

**Gate/bác bỏ:** Worst-adapter performance gains ≥2 pp vs pooled at fixed bytes; dừng if benefit only from more cal data.


#### N05 — Kernel noise crosses quantization margins (P1; S07)

Liên hệ V8.1: G10,A09

**Giả thuyết:** Quantized models may have more near-ties sensitive to batch-dependent numeric error; legal export parity at batch 1 may miss this.

**Thử nghiệm:** Repeated fixed prompts under varied batch/order/backend; log exact logits and margins; BF16 control.

**Đối chứng:** Native quantized kernel, deterministic mode, margin baseline.

**Gate/bác bỏ:** Excess flips beyond BF16 floor ≥1 pp and predicted by measured numerical noise; dừng if deterministic repeat identical.


#### N06 — Workload-dependent memory shadow price (P2; S07)

Liên hệ V8.1: G08,B01

**Giả thuyết:** Một byte weight tiết kiệm và một byte KV tiết kiệm có giá trị khác dưới concurrency và tail latency constraints.

**Thử nghiệm:** Measure SLO-constrained completed tasks at fixed VRAM, compare budget allocations for short/long mix.

**Đối chứng:** Joint KV-state, uniform weights, paged cache, fixed serving engine.

**Gate/bác bỏ:** Gain ≥10% SLO-compliant successes/hour at same quality; dừng if static allocation dominates across workloads.


#### N07 — Format conversion nonassociativity (P1; S07)

Liên hệ V8.1: G10,E09

**Giả thuyết:** Sequential requantization (W4→W3) may produce larger loss than direct BF16→W3 due to lost rounding information, not simply precision.

**Thử nghiệm:** Compare direct and staged legal exports with matched final bytes; count extra conversion compute and scale policy.

**Đối chứng:** Direct GPTQ/RTN, staged conversion, dequant/recalibrate.

**Gate/bác bỏ:** Excess NLL ≥0.005 and mitigation improves at same final bytes; dừng if direct/staged codes effectively identical.


#### N08 — Energy–quality disagreement (P2; S07)

Liên hệ V8.1: G07,G09

**Giả thuyết:** Tokens/s and GPU-seconds/success may not rank methods like energy/success if power draw differs with kernels and utilization.

**Thử nghiệm:** Sample NVML power on fixed GPU, integrate with idle-subtracted and total energy reported; repeated matched workload.

**Đối chứng:** Dense, uniform quant, mixed, same kernels and batch.

**Gate/bác bỏ:** Ranking reversal robust across repetitions, energy ≥10% improvement at quality noninferiority; dừng if power measurement noise dominates.


## 5. 12 phép thử ưu tiên (không phải 12 pilot tự động)

1. I01: Trực tiếp giải thích kết quả âm tính CNRG; ưu tiên cao nhất, không cần train proxy mới.

2. I02: Đối chứng variance có thể chạy từ per-document traces; tái sử dụng forward.

3. I03: Kiểm tra search overfitting trước khi tăng số candidate.

4. I04: Ứng dụng uncertainty vào quyết định, không phải chỉ báo cáo CI.

5. K02: Giải thích SEA không ổn định; phải giữ teacher-token parity.

6. K03: Cheap decoder control; nếu repair đơn giản thắng, dừng PTQ phức tạp.

7. K05: Causal factorial design phân biệt shared-error với verifier accuracy.

8. J01: Định lượng reachable correction; high overlap CoreQ, cần audit trước prototype.

9. L01: Tách rank tổng và sensitive coverage, kiểm tra với same-rank sets.

10. L07: Tối ưu profiling stopping có thể dùng chung data I02/I04.

11. J05: Phép chiếu softmax nullspace chính xác; novelty chỉ ở sketch efficiency.

12. L05: Sanity cho leakage và calibration selection; giá trị kiểm soát cao, không phải method mới.


## 6. Experiment suites và budget

S01 — Decision transfer & sequential selection: I01–I06,I08,L07. Dữ liệu: Per-document losses for legal plan pool; cal-fit/select/audit, dev documents. Ngân sách: CNRG cheap 12h (shared with original probes); no extra cap. Gate: I01 oracle diagnostic first; only then I02/I03/I04.

S02 — Calibration transport & observability: I07,L01–L06,L08. Dữ liệu: Activation sketches, domain mixture, grouped splits. Ngân sách: Discovery bucket only after gate/recorded amendment. Gate: No rank or data-selection prototype until matched-rank control.

S03 — Discrete geometry & reachability: J01–J08. Dữ liệu: Legal code moves, exact small-block enumeration, downstream sketches. Ngân sách: Discovery/prototype only after gate; not added to CNRG cap. Gate: CoreQ primary/code audit prerequisite; reject invalid moves.

S04 — Signed utility identification: K01–K04. Dữ liệu: Shared branches, teacher tokens, exact outcome, logits. Ngân sách: SEA cheap 12h (inside original cap). Gate: K02/K03 first if faithful controls fit; otherwise original gate first.

S05 — Reasoning causal decomposition: K05–K08. Dữ liệu: Fixed traces, task families, 2×2 component interventions. Ngân sách: Discovery only after gate. Gate: No use of final test; paired prompts not independent tokens.

S06 — Temporal memory: M01–M08. Dữ liệu: State traces, fixed-token replay, native cache parity. Ngân sách: Deferred; require new scope amendment. Gate: EF memory and runtime included; no native speed claim without kernel.

S07 — Deployment composition: N01–N08. Dữ liệu: Native draft/target, adapter and cache traces, power logs. Ngân sách: Deferred; after real kernel admission. Gate: Fixed target distribution; all variants resident bytes counted.

S00 — PGRE legal byte parity (original B01): Existing PGRE, not a 49th hypothesis. Dữ liệu: Legal pack ledger; exact feasible intersection or Pareto dominance. Ngân sách: PGRE cheap 12h existing gate. Gate: If no byte intersection, no matched-byte crossover claim.


## 4. Protocol và ngân sách

Ngân sách không đổi: 180h shared baselines + 3×(12h cheap +36h pilot +72h conditional) = 540h; thêm 120h discovery, 60h prototype, 180h reserve = 900h/tuần lý thuyết; 2.700h/3 tuần. Chưa xác minh quota/provider; actual 0h. Các suite mới không được cộng thêm cap. Chỉ 36h cheap của ba ứng viên sau admission. Thử nghiệm bổ sung nằm trong bucket đã duyệt hoặc có recorded amendment; nếu thiếu strong baseline, BLOCKED, không thay bằng RTN rồi claim novelty.

Original V7 gates giữ nguyên. Qwen3-1.7B/Llama-3.2-3B cho weight PTQ, Qwen3-4B/Llama-3.2-3B-Instruct cho SEA theo pilot; kiểm tra license/revision và BF16 competence trước. W3/W4, common quantized scope, matched packable bytes (≤0.01 bpw nếu không exact; ghi mismatch, Pareto nếu không feasible), same cal tokens, same forward/backward/teacher budget. Fake quant chỉ accuracy diagnostic, không claim speed.

Preregister primary contrast, minimum meaningful effect, sample unit và cost trước khi chạy; document/prompt/template cluster bootstrap 10k, paired CI, Holm cho 3 primary scale hypotheses, exploratory hypotheses chỉ tạo tín hiệu, không gọi confirmatory. Không tuning final test. 3 seeds 11/23/37; model/suite replication, effect direction và uncertainty. Kill = ngừng đầu tư nếu không qua practical gate; INCONCLUSIVE nếu thiếu power; BLOCKED nếu thiếu legal scope/control; REFUTED chỉ trong miền được test khi evidence đủ.


## 5. Novelty audit và kết quả phải nộp

16 source records, chủ yếu abstract hoặc selected sections, một nguồn CoreQ chỉ thứ cấp. Các hướng đã có strong overlap: interaction-aware search (CASA/CoopQ/MixQuant), decoder temperature (TempQuant), decision consequence (OnPTQ), joint KV/state, RTN idempotence/EF, bounded K/V attention, speculative decoding acceptance. Không coi bất kỳ mục nào là gap đã xác nhận. Các nguồn cũ của V7/V8.1 vẫn bắt buộc. Không đọc đầy đủ source code, không pin commits; repository audit chưa hoàn tất.

Khi có GPU, agent phải ghi config, split hashes, exact bytes, wall-clock, peak VRAM, forward/backward and teacher tokens, raw per-document losses, bootstrap, null/negative cases và failure logs. Lưu results, baseline comparisons, hypothesis validation, updated GPU ledger. Không chuyển Step 6 khi chưa được yêu cầu.


## Nguồn đối chiếu

R201 — [CASA](https://arxiv.org/abs/2609.25916) · Selected abstract/page. End-to-end cross-layer search already exists; I01–I06 must improve decision quality or transfer, not claim interaction discovery.

R202 — [CoopQ](https://aclanthology.org/2026.findings-acl.373/) · Primary publication page. Shapley interaction-based allocation; equal-query comparison mandatory.

R203 — [MixQuant v2](https://arxiv.org/abs/2607.23047) · Primary page; v2 dated 2026-12-01. Adaptive budget-aware allocation already occupied; I05 must compare transfer on held-out budgets.

R204 — [OnPTQ](https://arxiv.org/abs/2609.36828) · Primary abstract/page. On-policy and branch-consequence calibration already explored; K01–K04 require utility sign/coverage distinction and faithful adaptation.

R205 — [TempQuant](https://arxiv.org/abs/2611.22128) · Primary page/selected excerpts. Adaptive temperature and top-p already proposed; K03 tests residual benefit after decoder repair, not temperature adaptation itself.

R206 — [How Divergence Becomes Decision Flips](https://arxiv.org/abs/2610.00694) · Primary abstract/page; selected excerpt via search. Margin/divergence relationships already studied. K03 and N05 must quantify residual mechanism beyond known flip statistics.

R207 — [QuIP](https://arxiv.org/abs/2307.13304) · Primary abstract search. Adaptive quadratic rounding and incoherence already established. J02/J07 must exceed legal equal-query controls.

R208 — [Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/abs/2611.38968) · Primary page/selected text. Joint allocation, idempotence and error feedback already reported. M01–M03 are mechanism refinements with high overlap; no novelty claim.

R209 — [Runtime-Certified Bounded-Error Quantized Attention](https://arxiv.org/abs/2605.20868) · Primary page/selected text. K/V decomposition, adaptive fallback and local bounds already studied. M04 requires tighter safe bounds or explicitly statistical risk.

R210 — [When Is a Draft Accepted?](https://arxiv.org/abs/2606.30265) · Primary page/selected text. Acceptance margin and KL certificates already studied; N01 targets temporal streaks and N02 correlation under fixed target.

R211 — [Speculative Decoding Meets Quantization](https://arxiv.org/abs/2505.22179) · Primary abstract search. Tree verification overhead and quantized serving tradeoffs established; throughput benchmark needed.

R212 — [ML-SpecQD](https://arxiv.org/abs/2503.13565) · Primary abstract search. Multi-level MXFP4 drafts already proposed; avoid claiming quantized draft novelty.

R213 — [SpecQuant](https://arxiv.org/abs/2609.21704) · Primary abstract search. Adaptive multi-precision routing already explored; N01/N02 not merely combining speculation and quantization.

R214 — [KVQuant](https://arxiv.org/abs/2401.18079) · Primary abstract search. K/V asymmetry and pre-RoPE quantization already established; M04/M07 compare signed interaction or valid tighter bound.

R215 — [Q-Strata](https://aclanthology.org/2026.emnlp-main.2414/) · Primary search excerpt. Hierarchical MoE allocation already explored; not a new candidate in this round.

R216 — [CoreQ](https://acceptodds.com/papers/neurips2026-155856) · Secondary search excerpt ONLY, primary not verified. Reachable/unreachable mismatch target apparently already studied; J01 is high overlap, cannot promote without primary method/code audit.