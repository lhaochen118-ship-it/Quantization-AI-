# 05D — Mechanism-Driven Quantization | V8.3

## Executive summary
Vòng 3 mở rộng 42 phép kiểm chứng O–T (9 P0, 25 P1, 8 P2), nâng tổng danh mục Step 5 lên 170 (80 + 48 + 42). 34 mục Step 4 giữ nguyên, có chồng lấn cơ chế. Không phải 170 ý tưởng độc quyền. 17 hồ sơ nguồn được mở lại ở mức abstract/selected HTML/README, không phải 17 full-text/code audits. Không chạy model mới; reanalysis từ 768 cấu hình PGRE CPU đã biết. 0 GPU-hours, không final test, không chọn main/backup, Step 5 BLOCKED. Không thay đổi V7 gates.

## 1. Reanalysis: cấu trúc bài toán allocation
Dữ liệu đầu vào: raw_results/pgre_all_plans.csv (6 mạng digits MLP: plain và residual, seed 11/23/37). Mỗi mạng có hai Boolean cubes 6 chiều, baseline W4g32; nâng từng layer lên W4g16 hoặc W8g32. Hai cube dùng chung baseline, thêm một cấu hình global W4g8. Không có model mới. Mỗi edge là thêm một upgrade hợp lệ trong cube; mỗi square là hai upgrade trên cùng anchor. Mọi edge có delta bytes dương theo payload ledger CPU. NLL ở đây nats/example classification, không phải nats/token LLM. Ngưỡng 0.0001 dùng mô tả, chọn sau khi đã có dữ liệu; không phải mức ý nghĩa hay gate LLM.

- 2.304 edges: 842 (36.55%) làm tăng dev NLL >0.0001; 879 làm tăng cal NLL. 550 (23.87%) đảo dấu gain với cả hai độ lớn >0.0001. Các nhóm seed và edge có phụ thuộc; không báo IID confidence interval.
- 2.880 squares: 624 complementarity >0.0001; 858 substitution <−0.0001; 1.398 còn lại trong ngưỡng. Đây là discrete interaction, không phải bằng chứng cơ chế cancellation; có thể do scale, input distribution, nonlinearity.
- 18 global plans có ít nhất một local plan không vượt byte của global; chọn local bằng cal NLL. 13/18 local cal-selected Pareto-dominate global được so sánh trên dev. Dev oracle có ít nhất một local dominator ở 17/18 (post-hoc, không được dùng chọn phương pháp). Khác V8 cap comparisons; không exact byte equality, không đối chứng native LLM, không phản bác paper global granularity.
- Offline greedy replay tại cardinality 2/3/4 của từng cube (36 trường hợp): exact cal oracle đạt cùng cal NLL với greedy ở tất cả trường hợp; mean cal regret 0, mean dev regret 0.0024809608 cho cả hai. Exact oracle dùng nhiều queries hơn; không là equal-query benchmark. Nonmonotone và non-submodular không tự động khiến greedy thất bại. Đây là negative result đối với việc ưu tiên search complexity trong phạm vi dữ liệu cũ.

Tái lập: `python reanalyse_round3.py` trong round3 (pandas, numpy). Raw data không sửa. Các bảng upgrade_edges, interaction_squares, structure_summary, dominance, greedy_replay và stdout đi kèm. Rerun kiểm tra hashes. Không có train hoặc model inference mới.

## 2. Các hướng phương pháp có chiều sâu
### M3-A — Nonmonotone Precision Repair: cấu trúc lợi ích của nâng precision
Định nghĩa F(S)=L(empty)−L(S), với S là tập nâng precision và mọi cấu hình đúng layout. Gain g_i(S)=F(S+i)−F(S). Monotonicity đòi g_i(S)≥0; submodularity đòi g_i(S)≥g_i(T) nếu S⊆T. Đo C_ij(S)=F(S+i+j)−F(S+i)−F(S+j)+F(S); C>0 là complementarity, vi phạm diminishing returns tại square đó. Hai điều kiện là khác nhau. Không suy ra greedy regret chỉ từ tần suất violations.

Trong xấp xỉ quadratic gần điểm có gradient nhỏ, giả sử residual output e=e_i+e_rest và metric PSD H. Phục hồi i cho residual e_rest. Change loss ≈ −0.5 e_i^T H e_i − e_i^T H e_rest. Nếu cross term đủ âm, phục hồi có thể tăng loss dù giảm local weight error. Đây là hệ quả của mô hình quadratic, không định lý cho full transformer; gradient tuyến tính và sự thay đổi Jacobian có thể phá dự đoán. Đối chứng frozen-scale, nested grid, exact dense restoration; đo cross term trên dev. Một candidate optimum trên nested feasible sets vẫn không thể kém đi nếu objective và feasible set thực sự lồng nhau; không mâu thuẫn với từng phép upgrade cụ thể gây hại.

Thuật toán giả định: chọn anchor hợp lệ; ước lượng paired gains với uncertainty; chỉ xét bundle khi cross term dự báo gain có giá trị và exact-cal greedy có regret; admission bằng byte và forward budget; confirm qua độc lập cal-audit. Complexity O(n) đơn, O(n²) square nếu enumerate; sparse screening phải so với equal-query direct search/CASA/CoopQ/MixQuant. Nếu greedy gần oracle (như CPU hiện tại), dừng bundle method và ưu tiên transfer I01. Link O01/O02/O03/O06/Q01.

### M3-B — Legal Pareto Frontier and Transfer
Đối với hai cấu hình a,b, a dominates b nếu B(a)≤B(b), L(a)≤L(b) và ít nhất một strict. Không cần padding giả cho bằng byte để kiểm tra dominance; tuy nhiên không được gọi là matched-byte experiment. Tách best-cal plan của từng family và oracle dev (chỉ phân tích), log slack, native payload+metadata và measured runtime. Chọn điểm Pareto có uncertainty bằng document-level paired CI; xác minh selection không dựa final. So global groups, local bits, BALANCER low rank, MixQuant và same-cap uniform alternatives. Nếu local chỉ thắng khi dev oracle biết trước, ưu tiên calibration transfer; nếu không có native legal pack thì không claim deployable. Link O04/O05/O07, I01–I04, B01.

### M3-C — Prefix Divergence / Recovery Decomposition
Với decoded distributions p_t,q_t trên cùng prefix, maximal coupling có mismatch probability TV(p_t,q_t)=0.5 sum |p−q|. Đây là công thức đã biết, không novelty. Đặt h_t=E[TV(p_t,q_t)|T≥t] với expectation trên shared prefix còn sống và EOS absorbing; P(T>t)=product_{s≤t}(1−h_s) dưới stepwise maximal coupling. Không thay mean TV teacher-forced vào product khi distribution shared prefix khác. Token divergence không đồng nghĩa semantic failure; test recovery trong sandbox có state equality xác định. Dùng common random draws, exact categorical coupling; greedy và independent sampling là controls. 2×2 prefix-source/continuation test là controlled intervention trên valid prefixes, không claim natural direct/indirect effects. So OnPTQ, TempQuant, entropy/margin và overthinking penalty. Nếu survival proxy không cải thiện held-out prediction hoặc semantic recoverability không đo được, không phát triển objective. Link P01–P06, K02/K04.

### M3-D — Quantizer Lattice Attribution
Với scalar quantizer q_s(w)=s*clip(round(w/s),l,u), đổi scale có thể đổi cả reconstruction của code cũ và code assignment. 2×2 precision scale s (full/rounded) × code (frozen/recomputed) tách hiệu ứng, không đồng nhất scale với rounding. Nested lattice thí nghiệm chỉ hợp lệ nếu mọi coarse reconstruction biểu diễn được chính xác trong fine grid, phạm vi clipping không đổi và format cho phép. Fine-grid optimum của objective cố định không thể kém coarse optimum, nhưng independently rounded grid có thể kém về downstream loss. Test exact restoration và continuous reachability bound (không coi là attainable discrete result); check code crossing, group layout, metadata. FPTQuant đã có transforms hợp lệ, CoreQ đã có mismatch correction và beam rounding. Đóng góp dự kiến là phân lập cơ chế, không claim kỹ thuật cũ. Link Q01–Q07, J01/J04.

### M3-E — Functional Routing Regret (deferred)
Với fixed expert set và normalized weights a_e, residual mixture r=sum_e a_e r_e. Squared norm = sum a_e²||r_e||² + 2 sum_{e<f} a_e a_f <r_e,r_f>. Vì vậy independent expert metric bỏ qua cross terms, nhưng routing changes làm công thức fixed-route không đủ. Test frozen routing rồi free routing; 2×2 route weights × expert weights; measure functional replacement error ở top-k swap cùng margin, không chỉ expert ID. So MENDS-MoE, NatScale, MoEQuant, Q-Strata. New MoE model access, memory and runtime are not admitted; defer entire suite unless approved and prior gates pass. Link R01–R07.

### M3-F — Evaluation and Checkpoint Transport (guardrails)
Đo per-task correctness matrix dense-correct/quant-wrong và dense-wrong/quant-correct; accuracy delta = P(help)−P(harm). Đồng nhất thức không novel; Illusion of Equivalency đã có correctness agreement. Blind parser audit có thể tách chênh lệch đo lường: (Acc_quant,strict−Acc_dense,strict)−(Acc_quant,verified−Acc_dense,verified). Chỉ dùng verifier đã kiểm tra, không sửa parser theo final. Censoring report theo fixed max tokens và timeout, paired document/prompt cluster; không IID token. Checkpoint transfer cần cùng architecture/tokenizer và checkpoint sequence pin; test near-cell crossing vs equal norm random delta, hold scale; so PTQ scaling law và LoftQ/adapter baseline. Không claim causal effect of alignment nếu checkpoint/prompt confounded. Link S01–S07, T01–T07.

## 3. Protocol, budgets, scientific gate
Mục tiêu chính vòng 3 là xác định bottleneck, không quảng bá 42 methods. Giữ nguyên 900 GPU-hours/tuần lý thuyết (180 shared + 36 cheap + 108 controlled + 216 expansion + 120 discovery + 60 refinement + 180 reserve); 30 accounts × 30h chưa xác minh. 42 phép thử không cộng thêm giờ. 12h/candidate cheap, 36h controlled, 72h expansion là hard caps trong V7, chỉ sau admission và pass gate. R31 reuse PGRE/CNRG, R32 reuse SEA, R35 reuse traces; R33 chỉ legal toy/trace trong scope, R34/R36 deferred. Không tái lập baseline bằng proxy rồi gọi official. Nếu 12h không đủ, báo BLOCKED; không tự đổi model/dataset. Đo smoke cost trước khi cấp job. R31 và R32 có thể dùng chung prefill/logit cache nhưng không reuse final data. Giữ nguyên I01/I02/K02/K03 và byte parity từ V8.2, không thay thế bằng 9 P0 mới; O03 conditional vì greedy CPU negative. S01/S04 là guardrails, không độc lập novelty.

Các gate trong registry là effect thresholds đề xuất (chưa calibrate bằng variance LLM); trước chạy phải ghi prediction, comparator, sample unit, exact split, primary metric, paired bootstrap CI, cost, minimum meaningful effect, multiple comparison treatment. Tối thiểu 2 model settings khác nhau khi claim lặp lại; không gọi family generalization nếu thiếu model families độc lập. Pilot descriptive, confirmatory preregister một primary endpoint/method; Holm hoặc predeclared FDR theo family, report all attempts. Nhóm NLL token phải cluster document; task metric cluster prompt/family; paired interventions dùng cùng inputs/seed. No final test until approved. Stop on inadequate effects, unverified legal layouts, or comparator mismatch. Negative result is valid result. Không infer từ CPU model sang LLM. Không bảo đảm A* acceptance.

## 4. Novelty audit boundaries
17 hồ sơ nguồn xem source_audit_round3.csv; primary abstracts/selected HTML/README, một mirror thứ cấp. Existing V8.2 audit vẫn authoritative cho OnPTQ/TempQuant/CASA/CoopQ; không đọc lại toàn bộ code, appendices, license, commit. Nhiều hypothesis là controls/replications (Q01, S01, S04, S02, P01), không novelty claims. Gần nhất: MixQuant và Quantization Damage cho structural allocation; CoreQ và FPTQuant cho lattice/transforms; MENDS-MoE, NatScale, MoEQuant, Q-Strata cho route; paired panels/Illusion of Equivalency cho evaluation; DPQ cho calibration; PTQ scaling law cho transfer. Nếu closest work đã kiểm tra đúng cơ chế, hạ priority hoặc merge. No certified unique idea.


## 5. Registry: 42 falsifiable hypotheses

### Nhóm O — Discrete Allocation Structure

#### O01 — Nonmonotone legal upgrades (P0)

**Giả thuyết:** Nâng bit hoặc giảm group size ở một tensor có thể làm tăng loss thật dù giảm lỗi reconstruction; sai số cũ từng bù cho sai số khác.

**Phép thử:** Replay cùng prompt trên hai anchor W3/W4, giữ nguyên mọi tensor khác; log local error, signed NLL gain; đối chứng phục hồi BF16 và quantizer lưới lồng nhau.

**Đối chứng:** RTN/GPTQ, native scale re-fit, frozen scale, restoration; same query count.

**Gate / bác bỏ:** Tỷ lệ edge có ΔNLL bất lợi >0.001 nats/token với CI theo document; ưu tiên nếu >10% ở 2 models và không giải thích hết bằng packing; dừng nếu gần zero.

**Liên hệ V8.2:** B05,B06,A06 · R31 · Chưa kiểm chứng.

#### O02 — Submodularity violation map (P0)

**Giả thuyết:** Lợi ích nâng hai tensor có thể lớn hơn tổng lợi ích riêng, làm hỏng giả định diminishing returns của greedy.

**Phép thử:** Chọn 6–8 blocks theo stratified layer sampling; 2^6 masks hoặc random squares tại 2 anchors; đo second discrete difference.

**Đối chứng:** CASA, CoopQ, independent greedy, random squares; cùng budget.

**Gate / bác bỏ:** Tỷ lệ complementarity >0.001 và greedy regret giảm ≥10% khi xét bundles ở dev; dừng nếu bundle search không thắng equal-query.

**Liên hệ V8.2:** B05,A10,I04 · R31 · Chưa kiểm chứng.

#### O03 — Exchange barriers (P0)

**Giả thuyết:** Có cấu hình là local optimum đối với swap đơn nhưng còn cải thiện lớn với swap đôi cùng byte.

**Phép thử:** Trên subspace 6–8 tensors enumerate exact legal masks; tìm 1-swap optimum và 2-swap escape; test multi-start.

**Đối chứng:** Greedy, random restart, CASA/CoopQ, equal forwards, legal bytes.

**Gate / bác bỏ:** ≥10% relative regret reduction trên nontrivial oracle gap, ít nhất 2 models; dừng nếu random restart tương đương.

**Liên hệ V8.2:** H02,I04 · R31 · Chưa kiểm chứng.

#### O04 — Dominance under unequal bytes (P0)

**Giả thuyết:** Local precision có thể thắng global không cần exact byte equality nếu đạt Pareto dominance thực tế, nhưng tỷ lệ dominance giảm khi dùng held-out selection.

**Phép thử:** Tạo frontier cal và dev của legal pack; select bằng cal và audit; so sánh actual serialized bytes, không padding giả parity.

**Đối chứng:** Uniform group sweep, BALANCER, MixQuant, global cap oracle; cùng dtype.

**Gate / bác bỏ:** Dev dominance (bytes ≤, NLL ≤ và một strict) lặp ở 2 budgets/2 models; bác bỏ claim nếu chỉ dev oracle thắng.

**Liên hệ V8.2:** B01,G02 · R31 · Chưa kiểm chứng.

#### O05 — Nested-budget incompatibility (P1)

**Giả thuyết:** Tập tensor nên nâng bit tại budget lớn không nhất thiết chứa tập optimal ở budget nhỏ.

**Phép thử:** Enumerate bit masks tại 3–5 budgets; đo chi phí ép nested path và reallocation.

**Đối chứng:** MixQuant, independent per-budget search, nested greedy, actual bytes.

**Gate / bác bỏ:** Nested policy làm tăng dev regret ≥10% so independent tại cùng total profiling; nếu không thì dùng nested đơn giản.

**Liên hệ V8.2:** I05,B10 · R31 · Chưa kiểm chứng.

#### O06 — Repair-set complementarity versus quantizer re-fit (P1)

**Giả thuyết:** Tương tác dương/âm giữa hai layer chủ yếu xuất phát từ dequantized residual cancellation hoặc scale re-fit; hai cơ chế có dự đoán khác nhau.

**Phép thử:** Factorial: frozen code/scale, reoptimized code/scale, dense replacement; đo logit cross term và NLL interaction.

**Đối chứng:** CoreQ, GPTQ, equal codebook constraints, matched residual norm.

**Gate / bác bỏ:** Cross term dự báo dấu interaction ngoài mẫu >65% sau kiểm soát scale; dừng nếu không hơn anchor baseline.

**Liên hệ V8.2:** A01,J04 · R31 · Chưa kiểm chứng.

#### O07 — Robust budget swap certificates (P1)

**Giả thuyết:** Có thể bỏ qua phần lớn swaps bằng cận confidence trên gain/byte mà không bỏ lỡ nghiệm tốt.

**Phép thử:** Successive elimination trên paired documents, alpha spending cho các lần nhìn; replay fixed candidate pool.

**Đối chứng:** Uniform sampling, successive halving, direct search; fixed max tokens.

**Gate / bác bỏ:** ≥20% giảm forward tokens tại dev regret noninferiority margin 0.001 NLL; dừng nếu undercoverage hoặc mất optimum.

**Liên hệ V8.2:** I02,I04 · R31 · Chưa kiểm chứng.

### Nhóm P — Autoregressive Trajectories

#### P01 — First-divergence survival (P0)

**Giả thuyết:** Tốc độ lần đầu lệch token không được quyết định bởi mean KL mà bởi tích lũy TV dọc shared prefix; predictive survival giúp phân loại risk.

**Phép thử:** Dùng maximal coupling của hai phân phối decoding trên prefix chung, EOS absorbing; ghi hazard và kiểm tra survival curve trên cùng câu hỏi.

**Đối chứng:** Shared seed sampling, greedy margin, teacher-forced mean KL; fixed temperature/top-p.

**Gate / bác bỏ:** Brier survival giảm ≥10% so KL predictor trên held-out prompts; không kết luận semantic damage từ token divergence.

**Liên hệ V8.2:** C08,K04 · R32 · Chưa kiểm chứng.

#### P02 — Recoverability after matched divergence (P1)

**Giả thuyết:** Hai divergence cùng mức TV có xác suất trở lại cùng semantic state khác nhau; thời điểm và loại action mới quyết định recovery.

**Phép thử:** Tại prefix chung, sample branch mismatch có kiểm soát; oracle state equivalence trên mock tool và arithmetic states, same continuation.

**Đối chứng:** Random matched-TV branches, dense continuation, quant continuation; no invalid forced tokens.

**Gate / bác bỏ:** Difference recovery ≥5 pp giữa matched branches và replicates; dừng nếu chỉ do task difficulty/horizon.

**Liên hệ V8.2:** C03,C04 · R32 · Chưa kiểm chứng.

#### P03 — Path-mediated versus immediate damage (P0)

**Giả thuyết:** Sai số ở decoding trajectory có thể chiếm phần lớn task damage dù conditional logits trên shared prefixes gần nhau.

**Phép thử:** 2×2 prefix source dense/quantized × continuation policy dense/quantized; align states theo môi trường, đo controlled contrast; không gọi natural mediation.

**Đối chứng:** Teacher-forced KL, OnPTQ, matched valid prefixes; common random numbers.

**Gate / bác bỏ:** Controlled prefix contrast ≥2 pp và lặp trên 2 task types; dừng nếu continuation-only giải thích hết.

**Liên hệ V8.2:** K04,C10 · R32 · Chưa kiểm chứng.

#### P04 — Top-p boundary discontinuity (P1)

**Giả thuyết:** Quantization gây thay đổi tập token được sampling qua ranh giới nucleus, ngoài biến đổi logits trong tập hỗ trợ cố định.

**Phép thử:** Replay logits cùng prefix ở T/top-p grid; decomposition full-softmax, fixed dense support, natural support; exact renormalization.

**Đối chứng:** TempQuant, greedy, top-k, unmodified decoder; equal token cap.

**Gate / bác bỏ:** Fixed-support control giảm ≥20% TV gap và ≥1 pp task loss; dừng nếu chỉ do T hoặc không chuyển giao.

**Liên hệ V8.2:** K03,A09 · R32 · Chưa kiểm chứng.

#### P05 — Risk concentration in branch fan-out (P1)

**Giả thuyết:** Một vài shared prefixes có nhiều nhánh khả thi nhưng downstream reward khác biệt mạnh; utility variance theo branch tốt hơn entropy.

**Phép thử:** Enumerate k plausible actions trong sandbox; estimate reward range với repeated rollouts, split prefix families.

**Đối chứng:** Entropy, margin, consequence-only, OnPTQ; equal branch/teacher tokens.

**Gate / bác bỏ:** ≥10% relative improvement in harmful-flip AUPRC và matched success; dừng nếu không hơn consequence-only.

**Liên hệ V8.2:** C08,C09 · R32 · Chưa kiểm chứng.

#### P06 — Horizon-normalized failure hazard (P1)

**Giả thuyết:** Sau khi tính số bước và trạng thái task, quantization có thể tăng hazard lỗi trên mỗi bước chứ không chỉ kéo dài reasoning.

**Phép thử:** Đo discrete survival với competing risks success, invalid action, timeout; fixed max steps; censoring ghi rõ.

**Đối chứng:** Dense length-matched, TempQuant, overthinking logit penalty.

**Gate / bác bỏ:** Hazard difference ổn định ≥5 pp cumulative failure at fixed horizon; không diễn giải causal nếu conditioning selection.

**Liên hệ V8.2:** C05,G07 · R32 · Chưa kiểm chứng.

#### P07 — Decoder intervention transport (P2)

**Giả thuyết:** Một decoder correction học trên arithmetic có thể không chuyển sang code/tool task, vì quantization thay đổi support chứ không chỉ temperature.

**Phép thử:** Fit T/top-p và small logit adjustment trên cal tasks; test dev task families, compare full PTQ.

**Đối chứng:** TempQuant, per-domain decoder oracle (diagnostic), no correction, same token budgets.

**Gate / bác bỏ:** Cross-domain benefit retains ≥50% cal effect; nếu không, không tuyên bố decoder-only repair tổng quát.

**Liên hệ V8.2:** K03,C06 · R32 · Chưa kiểm chứng.

### Nhóm Q — Quantizer Lattice and Format

#### Q01 — Nested lattice control (P0)

**Giả thuyết:** Nonmonotone upgrade giảm đáng kể khi fine grid chứa exact coarse values; phần còn lại liên quan nonlinear function error.

**Phép thử:** Construct fixed integer nested levels with legal same scale, compare independently refit quantizer and exact old-value embedding; check representability, separate toy/native.

**Đối chứng:** RTN/GPTQ, same clipping bound, dense restore; no fake byte claim.

**Gate / bác bỏ:** Harm edge fraction giảm ≥25% relative dưới nested lattice; dừng nếu no change or only range confounding.

**Liên hệ V8.2:** J03,J04,N07 · R33 · Chưa kiểm chứng.

#### Q02 — Scale rounding interaction (P1)

**Giả thuyết:** Làm tròn scale FP16/FP8 có thể gây thêm code crossings khi code được recompute, vượt error trực tiếp của scale metadata.

**Phép thử:** 2×2 full vs rounded scale × freeze vs recompute codes; compute crossings and output NLL, exact pack.

**Đối chứng:** MXFP4/NVFP4 format-compliant exporter, RTN, same codes when frozen.

**Gate / bác bỏ:** Interaction ≥10% total measured gap và giữ dấu ở 2 models; dừng nếu negligibly small.

**Liên hệ V8.2:** B03,J03 · R33 · Chưa kiểm chứng.

#### Q03 — Gauge robustness across activation domains (P1)

**Giả thuyết:** Trong các phép biến đổi tương đương dense, transform tối ưu cho calibration có thể mất ổn định trên shifted inputs vì outlier relocation.

**Phép thử:** Dùng FPTQuant legal transforms và identity; fit on cal A, compare B; dense parity including RoPE/GQA and epsilon.

**Đối chứng:** FPTQuant, SmoothQuant, QuaRot/SpinQuant, equal optimization steps.

**Gate / bác bỏ:** ≥10% degradation of gain on shift; robust transform improves worst-domain NLL ≥0.005 at same mean tolerance 0.002.

**Liên hệ V8.2:** E09,E03 · R33 · Chưa kiểm chứng.

#### Q04 — Grouped permutation locality (P1)

**Giả thuyết:** Hai permutation giữ cùng per-channel weight statistics nhưng phá/giữ grouping alignment dẫn tới khác biệt, vì contiguous pack và scale sharing.

**Phép thử:** Test legal compensated permutations with preserved weight histogram, equal group sizes; compare affinity-to-pack alignment.

**Đối chứng:** Random permutation, contiguous, covariance clustering; include all inverse transform costs.

**Gate / bác bỏ:** ≥10% less NLL damage at equal bytes and throughput within 5%; dừng nếu gains vanish after kernel parity.

**Liên hệ V8.2:** B08,E09 · R33 · Chưa kiểm chứng.

#### Q05 — Rounding code saturation map (P1)

**Giả thuyết:** Tỷ lệ saturated codes không đủ; phần activation-weighted mass của những weights bị bão hòa quyết định clipping damage.

**Phép thử:** Clip sweep, compare equal saturation counts with different activated directions; held-out regression to marginal clipping gains.

**Đối chứng:** AWQ/GPTQ, max-abs and percentile clipping; fixed legal scale.

**Gate / bác bỏ:** Weighted saturation adds ≥10% held-out prediction gain vs saturation/norm; reject if only tuning data benefit.

**Liên hệ V8.2:** J06,E08 · R33 · Chưa kiểm chứng.

#### Q06 — Compensator transfer bound (P1)

**Giả thuyết:** Correction học từ quantized input chỉ có giá trị nếu residual nằm trong subspace ổn định giữa cal/dev; high reachability cal alone không đủ.

**Phép thử:** Exact small-block code moves and continuous upper bound on cal, evaluate same chosen move dev; measure subspace angles.

**Đối chứng:** CoreQ and beam variant, GPTQ, low-rank oracle only diagnostic.

**Gate / bác bỏ:** Subspace stability predicts held-out repair gain ≥10% beyond cal reachability; dừng nếu CoreQ already matches.

**Liên hệ V8.2:** J01,E10 · R33 · Chưa kiểm chứng.

#### Q07 — Quantized tied-scale collision (P2)

**Giả thuyết:** Shared scale groups có thể buộc two functionally distinct tensor regions cạnh tranh dynamic range; tách group có lợi khi activated residual conflict lớn.

**Phép thử:** Hold weight precision, test legal split/merge group plus equal-byte uniform alternatives; analyze signed conflict.

**Đối chứng:** GPTQ, per-channel, uniform fine grouping, BALANCER where applicable.

**Gate / bác bỏ:** ≥0.005 dev NLL improvement at same bytes, no added incompatible kernel; if not drop.

**Liên hệ V8.2:** J08,B03 · R33 · Chưa kiểm chứng.

### Nhóm R — MoE Functional Routing

#### R01 — Expert replacement regret (P1)

**Giả thuyết:** Router flip chỉ gây hại nếu expert thay thế có function mismatch cao tại chính input; top-k mismatch alone không đủ.

**Phép thử:** Replay dense/quant router on identical token, force valid expert choice; compare output with actual mixture coefficients and downstream NLL.

**Đối chứng:** MENDS-MoE, NatScale, MoEQuant; matched top-k margin and usage.

**Gate / bác bỏ:** ≥10% improvement in harmful-routing ranking over margin-only; equal compute and held-out tasks.

**Liên hệ V8.2:** F02,K01 · R34 · Chưa kiểm chứng.

#### R02 — Mixture cancellation across experts (P1)

**Giả thuyết:** Hai expert residuals co-activated có thể triệt tiêu; weighting errors độc lập làm sai allocation gain.

**Phép thử:** Measure weighted residual inner products on shared routed tokens; quantize each and joint; frozen routing first, free routing later.

**Đối chứng:** NatScale, MoEQuant affinity, independent expert errors, CoopQ analog.

**Gate / bác bỏ:** Joint residual cross term improves gain prediction ≥10% and budgeted regret ≥10%; reject if ranking no gain.

**Liên hệ V8.2:** A01,F02 · R34 · Chưa kiểm chứng.

#### R03 — Routing occupancy feedback (P1)

**Giả thuyết:** Weight-only error làm đổi distribution of expert inputs, khiến experts được calibration theo dense routes bị lệch có hệ thống.

**Phép thử:** Collect dense and quantized occupancy; calibrate with matched expert-token count but different input states; freeze router control.

**Đối chứng:** MoEQuant, MENDS-MoE, NatScale, standard PTQ.

**Gate / bác bỏ:** ≥0.005 NLL gain beyond expert balance at matched compute; dừng nếu occupancy drift negligible.

**Liên hệ V8.2:** D03,K04 · R34 · Chưa kiểm chứng.

#### R04 — Expert budget as conditional coverage (P2)

**Giả thuyết:** Một expert rare nhưng có unique functional coverage cần precision hơn expert có nhiều substitutes; frequency is confound.

**Phép thử:** For matched frequency, simulate alternative top-k experts, measure oracle replacement loss and conditional rarity.

**Đối chứng:** MoEQuant, Q-Strata, NatScale, frequency-only; no pruning claim.

**Gate / bác bỏ:** Conditional replacement predicts marginal bit gain ≥10% better; stop if proxy expensive or no allocation gain.

**Liên hệ V8.2:** F03,D05 · R34 · Chưa kiểm chứng.

#### R05 — Routing load redistribution cost (P2)

**Giả thuyết:** Even if task utility is preserved, quantization-induced routing shifts can increase peak load and tail latency in expert-parallel serving.

**Phép thử:** Trace native routed workload with fixed batches, same expert parallel layout; compare load and latency with dense-route replay.

**Đối chứng:** Dense routing, MENDS-MoE, uniform quant, same hardware; do not simulate real latency claim.

**Gate / bác bỏ:** P95 latency rises ≥5% at comparable accuracy and token rate; if no native MoE serving, defer.

**Liên hệ V8.2:** G01,F02 · R34 · Chưa kiểm chứng.

#### R06 — Expert-weight versus route-weight interaction (P1)

**Giả thuyết:** Quantized router probabilities alter expert residual weighting even when top-k set unchanged; stable membership not enough.

**Phép thử:** Factorial router logits quantization × expert quantization; isolate same set via clamp, preserve normalized weights.

**Đối chứng:** MENDS-MoE, router kept BF16, matched expert bits and logits.

**Gate / bác bỏ:** Interaction >0.005 NLL on same-set tokens, plus held-out benefit from reweight-aware control.

**Liên hệ V8.2:** F09,F02 · R34 · Chưa kiểm chứng.

#### R07 — Cross-domain coactivation topology (P2)

**Giả thuyết:** Expert coactivation graph may change more across domains than expert sensitivity ranks; shared coactivation-aware allocation can fail on domain shift.

**Phép thử:** Measure graph drift with same token counts; train one domain and evaluate other; compare covariance shrinkage to pooled graph.

**Đối chứng:** NatScale, MoEQuant, Q-Strata; equal profiling.

**Gate / bác bỏ:** Graph drift predicts dev regret ≥10% beyond frequency/rank drift; reject if no decision benefit.

**Liên hệ V8.2:** F03,H06 · R34 · Chưa kiểm chứng.

### Nhóm S — Measurement and Evaluation

#### S01 — Evaluation-channel decomposition (P0)

**Giả thuyết:** Part of measured quantization accuracy drop is due to answer serialization/extraction rather than solution validity; effect depends on parser.

**Phép thử:** Freeze outputs; blind exact parser vs semantic/unit-test verifier, audit disagreement on prespecified dev sample.

**Đối chứng:** Panel audit 2026, strict/relaxed parser, human adjudication, dense control.

**Gate / bác bỏ:** ≥1 pp differential parser bias with uncertainty; no optimization of parser on final test; if absent use strict parser.

**Liên hệ V8.2:** C05,K06,H08 · R35 · Chưa kiểm chứng.

#### S02 — Correctness transport matrix (P1)

**Giả thuyết:** Equal average accuracy may hide gains/losses with different task attributes; conditional flip matrix gives actionable targets beyond correctness agreement.

**Phép thử:** Pair per-problem results and stratify predeclared difficulty/skill; held-out prediction of harmful vs helpful flips.

**Đối chứng:** Illusion of Equivalency, correctness agreement, difficulty-only, mean accuracy.

**Gate / bác bỏ:** ≥10% predictive gain for flip categories, replicated strata; no claim of novelty for agreement metric alone.

**Liên hệ V8.2:** C01,H08 · R35 · Chưa kiểm chứng.

#### S03 — Budget censoring distortion (P1)

**Giả thuyết:** Fixed max tokens disproportionately censors quantized solutions; apparent accuracy ranking changes with whether timeout counted separately.

**Phép thử:** Run common tasks at nested budgets using shared trace prefixes; report anytime success and actual capped success.

**Đối chứng:** Token Inflation, overthinking penalty, dense fixed length, TempQuant.

**Gate / bác bỏ:** ≥2 pp rank change across budgets beyond sampling CI; reject if no change; never remove failures post hoc.

**Liên hệ V8.2:** C06,G07 · R35 · Chưa kiểm chứng.

#### S04 — Evaluation unit inflation (P0)

**Giả thuyết:** Token-level resampling yields overconfident estimates because within-document dependence varies by quantizer.

**Phép thử:** Use same raw token losses; compare IID vs document/block bootstrap, resample synthetic known clustered null to assess coverage.

**Đối chứng:** Cluster bootstrap, prompt-level paired test, hierarchical model; model/seed strata separate.

**Gate / bác bỏ:** Coverage gap ≥10 pp in prespecified synthetic null; if none, still retain valid cluster unit.

**Liên hệ V8.2:** H05,H09 · R35 · Chưa kiểm chứng.

#### S05 — Accuracy gain versus reliability tradeoff (P1)

**Giả thuyết:** Quantized model can improve pass@k but reduce reliability of consensus because answer correlation changes.

**Phép thử:** Matched k independent draws per task, oracle correctness, analyze agreement conditional on difficulty and answer count.

**Đối chứng:** Paired panel audit, BF16, stochastic decoding controls; equal total generated tokens.

**Gate / bác bỏ:** ≥2 pp difference in risk at fixed coverage, replicated; if agreement changes already fully described no method claim.

**Liên hệ V8.2:** K05,H08 · R35 · Chưa kiểm chứng.

#### S06 — Calibration leakage via teacher-generated answers (P1)

**Giả thuyết:** Teacher-generated calibration may accidentally replicate solution templates and inflate dev scores without true robustness.

**Phép thử:** Hash and semantic cluster teacher traces; hold entire template families out; compare random split at same tokens.

**Đối chứng:** Random cal, dedup, DPQ, grouped holdout; freeze task generator.

**Gate / bác bỏ:** ≥2 pp random-vs-grouped difference; dừng nếu overlap negligible; no final test access.

**Liên hệ V8.2:** L05,D04 · R35 · Chưa kiểm chứng.

#### S07 — Quantization benefit with cost-aware correctness (P2)

**Giả thuyết:** A method ranked best by mean correct/token may be dominated when task-level retry cost and timeout modeled jointly.

**Phép thử:** Use fixed real task traces to simulate predeclared retry policy; native latency where available; count all attempts.

**Đối chứng:** One-shot, fixed retry, token-budget matching, oracle cost lower bound.

**Gate / bác bỏ:** ≥5% difference success/hour or retry cost; defer if no reliable wall-time; no fabricated serving data.

**Liên hệ V8.2:** G07,N08 · R35 · Chưa kiểm chứng.

### Nhóm T — Checkpoint and Model Transfer

#### T01 — Checkpoint-local quantization stability (P1)

**Giả thuyết:** PTQ sensitivity may change sharply along a small fine-tuning path even when dense NLL improves smoothly.

**Phép thử:** Use same architecture/tokenizer with available intermediate SFT checkpoints; matched data and quantizer, compare sensitivity rank and regret.

**Đối chứng:** Base/instruct independent PTQ, transfer prior, scaling law predictor; no unsupported checkpoint interpolation.

**Gate / bác bỏ:** Rank transfer loses ≥10% regret vs fresh profile; if stable exploit warm start; defer if checkpoint series unavailable.

**Liên hệ V8.2:** H06,N04 · R36 · Chưa kiểm chứng.

#### T02 — Task-vector crossing density (P1)

**Giả thuyết:** Small fine-tuning deltas may cross quantization boundaries disproportionately when weights lie near thresholds; norm alone poorly predicts change.

**Phép thử:** Use real adapter deltas, freeze code scale, quantify crossing density and error; compare equal-norm random deltas.

**Đối chứng:** LoftQ, merge-then-quantize, adapter separate; same precision/bytes.

**Gate / bác bỏ:** Crossings predict merged error ≥10% better than norm; if absent do not develop specialized merging.

**Liên hệ V8.2:** N03,J07 · R36 · Chưa kiểm chứng.

#### T03 — Quantization robustness after alignment (P1)

**Giả thuyết:** Instruction tuning changes response entropy and downstream loss curvature so base-model robustness ranking may not transfer even with same weights architecture.

**Phép thử:** Paired base/instruct compatible checkpoints, same tokenizer; common completion likelihood and instruction dev separately; normalize dense gap.

**Đối chứng:** PTQ scaling laws, GPTQ, AWQ; no comparison across different tokenization.

**Gate / bác bỏ:** Cross-checkpoint ranking regret increase ≥10% in common task; if confounded by prompt, reject causal claim.

**Liên hệ V8.2:** K07,H06 · R36 · Chưa kiểm chứng.

#### T04 — Depth-matched proxy scaling (P1)

**Giả thuyết:** Layer count/model size alone less informative than residual gain normalized by depth and activation variance for transfer of layer scores.

**Phép thử:** Within family 1.7B/4B and separate family if approved; fit low-dimensional predictor leave-one-model-out.

**Đối chứng:** PTQ scaling law, local Hessian, relative layer index, size-only.

**Gate / bác bỏ:** ≥10% held-out prediction and regret gain, not merely fit; if two models only label exploratory.

**Liên hệ V8.2:** H10,H06 · R36 · Chưa kiểm chứng.

#### T05 — Vocabulary-head rare-token amplification (P2)

**Giả thuyết:** Quantizing shared embeddings changes rare-token logits more than common ones after controlling margin and frequency-related activation norm.

**Phép thử:** Input/output tied interventions preserving tie or separate diagnostic only, bin by frequency and dense margin.

**Đối chứng:** Head BF16, per-row RTN, GPTQ; count bytes of untied diagnostic separately.

**Gate / bác bỏ:** ≥5 pp harmful flips difference conditional on margin, reproducible; no recommendation to untie without budget.

**Liên hệ V8.2:** J08,D09 · R36 · Chưa kiểm chứng.

#### T06 — Cross-quantizer predictor failure (P1)

**Giả thuyết:** A layer score learned under RTN may transfer poorly to GPTQ/AWQ because correction alters residual orientation; method-conditioned features improve transfer.

**Phép thử:** Same candidate tensor moves under RTN, GPTQ, AWQ; held-out quantizer and model; compare rank transfer.

**Đối chứng:** Local Hessian, AWQ activation, actual per-quantizer profiling.

**Gate / bác bỏ:** ≥10% held-out regret reduction at same profiling cost; if direct profiling cheaper reject.

**Liên hệ V8.2:** L02,H10 · R36 · Chưa kiểm chứng.

#### T07 — Downstream task retention at equal dense competence (P2)

**Giả thuyết:** At same dense correctness and matched prompt difficulty, model families can have different quantized retention due to logit gap spectrum or curvature.

**Phép thử:** Stratify shared dense-correct/incorrect problems, match margins and task family; compare W3/W4 retention.

**Đối chứng:** PTQ scaling law, size, dense accuracy, margin baseline; held-out family.

**Gate / bác bỏ:** Predictive lift ≥10% across ≥3 families before claim; defer if only two model families.

**Liên hệ V8.2:** C02,H07 · R36 · Chưa kiểm chứng.

## 6. Hướng dẫn sử dụng
Đọc priority_9.csv, suite_plan_round3.csv, source_audit_round3.csv và original V7 pilot. Khôi phục GPU admission trước khi thực thi. V8.3 chỉ hoàn thành vòng phát triển giả thuyết và reanalysis; Step 5 BLOCKED.
