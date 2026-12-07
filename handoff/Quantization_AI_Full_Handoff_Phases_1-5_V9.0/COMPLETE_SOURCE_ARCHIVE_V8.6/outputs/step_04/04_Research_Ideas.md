# 04 — Research Ideas

**Quantization AI | V7 | 05/12/2026**  
**Gate: CONDITIONAL · Research hypotheses only · GPU 0h**

## 1. Executive summary
Mục tiêu là tìm một câu hỏi khoa học có thể bác bỏ, một proposed method khả thi và bằng chứng có khả năng tái lập, không phải cam kết một paper chắc chắn được NeurIPS chấp nhận. Đã tiếp nhận ZIP V6.1 (121 files), kiểm tra manifest SHA-256 không sai lệch, đọc hồ sơ điều khiển và 20 gaps/30 legacy hypothesis dispositions; tiếp tục targeted novelty audit với các nguồn công khai. Không chạy GPU. Đã phát triển **34 giả thuyết nghiên cứu/diagnostics có cơ chế riêng**, gộp vào **7 proposed methods**, chọn **3 pilot designs**. Tất cả chưa kiểm nghiệm. 18 records literature audit (17 kiểm tra live, 1 carry do HTML fail) và 5 repository pages, không phải full-text complete.

**Khuyến nghị sàng lọc:** SEA-PTQ (signed utility), PGRE (granularity envelope), CNRG (conditional nonlocal residual). Không chọn main/backup. CNRG có novelty risk cao hơn sau CoopQ, giữ vì cheap falsification giá trị. PGRE có đường negative result rõ; SEA-PTQ có giá trị ứng dụng mạnh nhưng cần kiểm soát verifier và task-dependent calibration. Tất cả đều có thể bị loại.

## 2. Những thay đổi sau Bước 3
- G03-01/02/03: CASA đã làm adjacency + true-loss swaps; CoopQ/SPQE đã làm Shapley interactions trên nhiều layers. Hạ novelty I04-01 từ 4/5 xuống 3/5. Chỉ kiểm tra anchor-conditioned nonlinear residual và equal-query held-out regret; nếu SPQE đạt tương đương, bỏ method.
- G03-04: N303 cho thấy global granularity thắng local restoration ở setup RTN4 cụ thể với +0.146 bpw và nội suy; BALANCER đã phân bổ bits/ranks từ gain curves. Cần actual packable budget, test crossover với quantizer mạnh. Nếu không có crossover, always-global là lựa chọn và no-go paper method.
- G03-06: MixQuant v2 01/12/2026 bổ sung mean-field, plan-aware buckets và regularization low-bit. Không claim tail penalty hoặc budget-adaptive calibration mới.
- G03-07/08/09/12: OnPTQ đã xét decision-consequence và refresh; App D.5 có consequence-only; App E thừa nhận short greedy limitation. M04-03 chuyển từ bảo toàn dense decision sang signed execution value, có helpful-flip controls. CSR semantic reward và FragCal-DC target data selection làm novelty hẹp thêm.
- G03-13–16: STEPQuant/LRB/BDR đã có lifetime, read-row, update direction. B chỉ giữ rare read-conditioned effect; defer vì state hooks, GPU and code constraints.
- G03-17–20: D hỗ trợ legality/real deployment. P043 HTML chưa truy cập lại được; không claim format effect ngoài prior selected PDF.

## 3. Scoring và lựa chọn
Dùng rubric kế thừa 25 novelty, 20 importance, 20 evidence (literature only), 15 theory, 10 practicality, 10 feasibility; mỗi dimension 1–5. Total=Σ(weight×rating/5). Điểm không phải xác suất thành công. Hard gates novelty/code/compute đều pending. Diagnostics có thể có điểm gần pilot nhưng không là paper method độc lập. Sensitivity test dùng 3 biến thể trọng số; ưu tiên portfolio diversity và cost-gated rather than rank only. Quyết định chủ quan của researcher: ưu tiên W-only PTQ, hai family nhỏ, actual integer storage, terminal utility, và baseline mạnh. Ngưỡng effect là practical minimum đề xuất, chưa power-calibrated.

| Pilot | Ý tưởng | Score | Câu hỏi chính | Cap h |
|---|---|---:|---|---:|
| P1 | I04-13 SEA-PTQ | 89 | Signed utility vs dense fidelity | 120 |
| P2 | I04-05 PGRE | 88 | When local beats global | 120 |
| P3 | I04-01 CNRG | 82 | Residual interaction beyond CoopQ/CASA | 120 |


- base: I04-13 (89.0), I04-05 (88.0), I04-01 (82.0), I04-15 (82.0), I04-19 (82.0).

- novelty_heavy: I04-13 (87.0), I04-05 (86.0), I04-02 (82.0), I04-15 (81.0), I04-19 (81.0).

- feasibility_heavy: I04-05 (92.0), I04-13 (89.0), I04-09 (86.0), I04-03 (85.0), I04-16 (85.0).

- evidence_heavy: I04-05 (88.0), I04-13 (88.0), I04-01 (83.0), I04-03 (83.0), I04-16 (83.0).


## 4. Danh mục 34 giả thuyết
Mỗi hypothesis có gap ID, legacy ID, closest sources, predicted effect, controls và falsifier. Các cap ngoài 3 pilots là ước tính standalone nếu được chọn sau này, không cộng vào tuần 1. Xem JSON/CSV/XLSX để có toàn bộ trường dữ liệu, URLs và rubric.


### I04-01 — Sparse nonlocal interaction graph
**G03-01;G03-03 · A03;A04;A05 · M04-01 · 82.0/100 · PILOT_DESIGN**  
**Mechanism:** Đo sai phân vector đầu ra tại một cấu hình đã quantize; chỉ chọn cạnh xa có interaction residual ổn định qua prompt, rồi dùng để xếp hạng các swap hợp lệ.  
**Prediction:** Cạnh xa được chọn dự báo thứ tự swap ngoài tập fit tốt hơn cạnh liền kề.  
**Closest work:** N301;N303;N401;P010;P041.  
**Control / metric:** CASA, random edges cùng số lần forward, scalar, exact swap search.; CoopQ/SPQE (same query budget); exact joint loss vs vector contrast / Regret oracle, swap win-rate, NLL.  
**Falsifier:** Không giảm regret 15% hoặc không thắng CASA cùng query trên cả hai model. Also kill if SPQE reproduces gains or novelty overlap is exact.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 120h; confidence low-medium.


### I04-02 — Finite-perturbation validity certificate
**G03-02 · A03 · M04-01 · 81.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** So độ cong trên đường nội suy giữa hai code hợp lệ với dự báo JVP; phát hiện khi tuyến tính hóa mất hiệu lực trước khi allocation.  
**Prediction:** Remainder ở mức nửa bước dự báo lỗi full step tốt hơn bitwidth.  
**Closest work:** N301;P041.  
**Control / metric:** Exact isolated, JVP norm, bitwidth classifier; giữ scale cố định. / AUROC lỗi surrogate, extra forwards.  
**Falsifier:** AUROC tăng dưới 0.05 ở family giữ lại.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 12h; confidence medium.


### I04-03 — Local decision regret not rank correlation
**G03-03 · A04;A05 · M04-01 · 81.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Tập trung vào cặp plan sát frontier, học chênh lệch loss thay vì xếp hạng toàn cục.  
**Prediction:** Pairwise accuracy sát frontier dự báo regret tốt hơn Spearman toàn tập.  
**Closest work:** N301;N303;N401;P041.  
**Control / metric:** Exact enumeration 6–8 blocks, scalar ranking, random search. / Budget-conditioned regret.  
**Falsifier:** Không giảm regret ở hai budget mới cùng lượt đo.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 12h; confidence medium.


### I04-04 — Third-order residual stress test
**G03-01;G03-02 · A03;A04 · M04-01 · 72.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Dùng sai phân bậc ba trên ba module để phát hiện interaction không thể biểu diễn bằng graph cặp; là test bác bỏ mô hình cặp, không phải thêm module.  
**Prediction:** Triple contrast lớn tập trung ở các vùng proxy thất bại.  
**Closest work:** N301;N401;P010;P041.  
**Control / metric:** Cặp xa/gần, additive prediction, shuffled triple. / Norm triple / joint delta.  
**Falsifier:** Triple dưới nhiễu hoặc không dự báo sai số plan.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 8h; confidence medium.


### I04-05 — Global-versus-local marginal return envelope
**G03-04 · A01;A02 · M04-02 · 88.0/100 · PILOT_DESIGN**  
**Mechanism:** So suất giảm loss trên byte gia tăng thực tế giữa thay group size toàn cục và các patch hợp lệ; học điều kiện crossover theo độ bão hòa quantizer.  
**Prediction:** Độ cong đường global và phân bố lợi ích patch dự báo khi local đáng mua.  
**Closest work:** N303;N308;P002;P008.  
**Control / metric:** Global g128/g64/g32, oracle local, BALANCER-style low-rank, GPTQ. / Regret so best legal plan, ΔNLL/byte.  
**Falsifier:** Không có crossover hoặc rule không hơn always-global tại 2 model.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 120h; confidence medium.


### I04-06 — Scale precision versus extra code bits
**G03-04 · A01;A02 · M04-02 · 73.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Tách lỗi scale rounding khỏi lỗi index rounding bằng factorial frozen codes; tìm trường hợp thêm byte cho scale tốt hơn thêm bit cho weight.  
**Prediction:** Gain scale phụ thuộc clipping và mức làm tròn scale, không chỉ weight MSE.  
**Closest work:** N303;N308;P002;P008.  
**Control / metric:** Cùng codebook, scale FP16/FP8, extra code bits, group size. / NLL/byte, clipping error.  
**Falsifier:** Không thắng lựa chọn group size cùng actual bytes.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 8h; confidence low.


### I04-07 — Transform transfer failure predictor
**G03-05 · A06 · M04-02 · 75.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Dùng thay đổi covariance trên subspace của quantization residual sau rotation để dự báo cross-domain loss, không học rotation mới.  
**Prediction:** Residual-weighted covariance shift dự báo domain transfer failure.  
**Closest work:** N306;N307;N403;P001;P007;P013.  
**Control / metric:** DRQ, unweighted covariance distance, random rotation, fixed no-rotation. / Worst-domain ΔNLL, held-out prediction.  
**Falsifier:** Không tốt hơn covariance thường hoặc domain variance ≤ seed variance.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 12h; confidence medium.


### I04-08 — Plan-conditioned tail surprise
**G03-06 · A04;E05 · M04-01 · 71.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Đo residual của MixQuant mean-field ở các plan cùng budget nhưng upstream khác nhau; kiểm tra tail regret sau tail regularization v2.  
**Prediction:** Một số plan có loss bất thường không được số lượng low-bit giải thích.  
**Closest work:** N301;N304;N312;N401.  
**Control / metric:** MixQuant v2, low-bit count, exact small oracle; same forward budget. / Worst-decile regret.  
**Falsifier:** Không còn tín hiệu sau MixQuant v2 hoặc cost vượt search trực tiếp.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 12h; confidence low.


### I04-09 — Feasible exchange integrality gap
**G03-03;G03-04 · A01;A02;A04;A05 · M04-02 · 79.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Đo chênh lệch optimum relaxed bytes và optimum packable; kiểm tra tác động block size và padding lên thứ hạng phương pháp.  
**Prediction:** Fractional matching làm đảo thứ hạng ở budget chặt.  
**Closest work:** N301;N303;N308;P002;P008;P041.  
**Control / metric:** Exact integer enumeration, interpolated bpw, pack-aware solver. / Actual byte violation, regret.  
**Falsifier:** Không có rank reversal trên feasible budgets.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 6h; confidence medium.


### I04-10 — Calibration diversity as residual coverage
**G03-05 · A06 · M04-02 · 71.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Chọn domain theo coverage eigendirection của residual chứ không theo embedding diversity; không thay quantizer.  
**Prediction:** Worst domain loss giảm khi coverage các hướng lỗi tăng.  
**Closest work:** N306;N307;N403;P001;P007;P013.  
**Control / metric:** Random, balanced domain, DRQ, embedding k-center; same tokens. / Worst-domain ΔNLL.  
**Falsifier:** Không hơn DRQ + balanced sampling.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 10h; confidence low.


### I04-11 — Swap hysteresis diagnosis
**G03-02;G03-03 · A03;A04;A05 · M04-01 · 67.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Đo chênh lệch gain khi swap được thực hiện ở anchor khác nhau, với cùng code candidates frozen để phân biệt re-calibration path dependency.  
**Prediction:** Độ biến thiên gain theo anchor dự báo search failure.  
**Closest work:** N301;N303;N401;P041.  
**Control / metric:** Freeze all codes vs recalibrate, same swap list. / Swap sign instability.  
**Falsifier:** Không có thay đổi dấu hoặc sign instability không dự báo regret.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 8h; confidence low.


### I04-12 — Layer rescue saturation test
**G03-04 · A01;A02 · M04-02 · 75.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Đo đường gain theo số patch tại cùng bits và so với global granularity; kiểm tra diminishing returns thay vì chọn layer top-k.  
**Prediction:** Single rescue overestimates local multi-patch return khi lỗi phân tán.  
**Closest work:** N303;N308;P002;P008.  
**Control / metric:** Exact joint restoration, global g, random restoration. / Marginal gain curvature.  
**Falsifier:** Không thấy lệch so additive hoặc không thay đổi decision frontier.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 8h; confidence medium.


### I04-13 — Signed execution advantage quantization
**G03-07;G03-08;G03-09 · C01;C02;C06 · M04-03 · 89.0/100 · PILOT_DESIGN**  
**Mechanism:** Đánh giá branch bằng utility thực, có dấu; chuyển xác suất khỏi hành động hại thay vì bảo toàn mọi dense action, gộp action tương đương ngữ nghĩa.  
**Prediction:** Giảm harmful semantic action mà không giảm beneficial flips, tăng success so OnPTQ-style.  
**Closest work:** N302;N402;N403;P014;P046;P047;P048;P049.  
**Control / metric:** OnPTQ-style, consequence-only, DPQ, RSQ, uniform and margin; same teacher tokens. / Paired task success, harmful minus helpful flips.  
**Falsifier:** Không tăng ≥2 pp trên 2 dev suites hoặc không tốt hơn same-cost OnPTQ-style; không claim nếu CI chứa 0.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 120h; confidence medium.


### I04-14 — Sequential rollout value estimation
**G03-07 · C01;C06 · M04-03 · 80.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Dừng sampling branch khi CI của advantage tách 0; dùng budget còn lại cho branch ambiguous.  
**Prediction:** Cùng teacher-token cap, estimates có ít sign error hơn fixed rollout.  
**Closest work:** N302;P014.  
**Control / metric:** Fixed 1/4/8 rollouts, short greedy, uniform length. / Sign error, tokens, rank agreement.  
**Falsifier:** Không giảm sign error 10% tương đối tại cùng cap.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 16h; confidence medium.


### I04-15 — Semantic action equivalence class
**G03-09 · C02 · M04-03 · 82.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Canonicalize JSON schema và trạng thái thực thi để phân biệt token flip vô hại với tool/argument sai.  
**Prediction:** Semantic mismatch dự báo failure tốt hơn token JS.  
**Closest work:** N302;N402;N403;P046;P048.  
**Control / metric:** Token mismatch, AST validity, execution state equivalence with labels hidden. / Failure AUPRC.  
**Falsifier:** Không tăng AUPRC 0.05 hoặc equivalence ambiguous >10%.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 8h; confidence medium.


### I04-16 — Beneficial flip veto
**G03-08 · C01;C06 · M04-03 · 81.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Tách dense-wrong / quant-right và dense-right / quant-wrong; chỉ bảo vệ lựa chọn theo utility oracle trên calibration.  
**Prediction:** Dense imitation sửa cả beneficial flips, signed rule giữ được chúng.  
**Closest work:** N302;P047;P049.  
**Control / metric:** Unsigned consequence, hard teacher imitation, label-blind random. / Net repair, task accuracy.  
**Falsifier:** Beneficial flips hiếm hoặc signed rule làm giảm success.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 8h; confidence medium.


### I04-17 — Risk migration occupancy audit
**G03-12 · C05;C06 · M04-04 · 75.0/100 · DEFER**  
**Mechanism:** Đo chênh distribution state của quantized policy qua các vòng PTQ; distinguish unseen states vs within-state changes.  
**Prediction:** State coverage gap dự báo failure sau update hơn boundary risk tại fixed states.  
**Closest work:** N302;P014.  
**Control / metric:** OnPTQ refresh, no refresh, OnQ student prefixes; same branch token budget. / Held-out risk mass, utility.  
**Falsifier:** Không hơn OnPTQ refresh hoặc density estimation không ổn định.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 12h; confidence medium.


### I04-18 — Coverage-aware replay reservoir
**G03-12 · C05;C06 · M04-04 · 71.0/100 · DEFER**  
**Mechanism:** Giữ state theo novelty occupancy và utility uncertainty; capped replay budget tránh quên state rủi ro cũ sau refresh.  
**Prediction:** Giảm worst-round harm so latest-only selection.  
**Closest work:** N302;P014.  
**Control / metric:** OnPTQ refresh, uniform reservoir, FIFO; same selected states/tokens. / Worst round task utility.  
**Falsifier:** Không có cải thiện qua 2 refresh; stale state làm hại.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 16h; confidence low.


### I04-19 — Success-constrained stopping distortion
**G03-10;G03-19 · C03;C05;D01;D05 · M04-05 · 82.0/100 · DEFER**  
**Mechanism:** Tách tác động quantization lên quyết định EOS và reasoning loop; đo hazard hoàn thành đúng, sai, và timeout.  
**Prediction:** Quantization tăng tail tokens vì giảm hazard correct stop hơn vì tốc độ token.  
**Closest work:** N310;N311;P014;P048.  
**Control / metric:** P048, matched max tokens, BF16 decoding settings. / Correct-stop hazard, restricted mean tokens.  
**Falsifier:** Hazard decomposition không giải thích inflation hoặc không ổn định.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 10h; confidence medium.


### I04-20 — Value-of-continuation calibration
**G03-10 · C03;C05 · M04-05 · 80.0/100 · DEFER**  
**Mechanism:** Ước lượng lợi ích tiếp tục reasoning so với dừng ở các prefix có answer verifier; điều chỉnh PTQ selection ở decision stop.  
**Prediction:** Giảm token/correct solve không làm giảm success.  
**Closest work:** N310;N403;P014;P048.  
**Control / metric:** Uniform, length-only, P048 decoding/QAT, OnPTQ-style. / Tokens per success, success, censoring.  
**Falsifier:** Không giảm token/correct solve 10% với success noninferiority 1 pp.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 24h; confidence low.


### I04-21 — Shift-robust abstention frontier
**G03-11 · C04 · M04-04 · 75.0/100 · DEFER**  
**Mechanism:** Dùng regret theo coverage và threshold frozen từ calibration thay vì ECE trung bình; đo shift theo nhóm.  
**Prediction:** Rule giữ selective risk dưới shift tốt hơn DPQ fixed mixture.  
**Closest work:** N305;N306;P046.  
**Control / metric:** DPQ, temperature scaling fitted only cal, uniform. / AURC, risk at coverage.  
**Falsifier:** Không giảm AURC hoặc coverage giảm >2 pp.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 10h; confidence medium.


### I04-22 — Utility-sensitive probability coarsening
**G03-11;G03-08 · C01;C04;C06 · M04-03 · 76.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Gộp các token khác nhau nhưng dẫn cùng action; phân rã KL thành semantic-class và intra-class để test mục tiêu distillation.  
**Prediction:** Intra-class KL lớn không dự báo task utility; class KL tốt hơn.  
**Closest work:** N302;N305;N306;N402;N403;P046;P047;P049.  
**Control / metric:** Full KL, top-k margin, DPQ, same semantic parser. / Utility prediction and class calibration.  
**Falsifier:** Không hơn full KL hoặc equivalence cannot be validated.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 10h; confidence low.


### I04-23 — Recovery versus irreversibility of tool errors
**G03-09 · C02 · M04-03 · 78.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Phân loại tool sandbox state có thể hoàn tác với state absorbing; đo recovery rate dưới quantization.  
**Prediction:** Cùng initial error, irreversible branch gây mất utility lớn hơn.  
**Closest work:** N302;P046;P048.  
**Control / metric:** Matched task difficulty, retry/no-retry, identical tool state. / Recovery probability, terminal success.  
**Falsifier:** Không thấy interaction retry × error class ngoài seed noise.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 8h; confidence low.


### I04-24 — Read-conditioned rare-write survival
**G03-13 · B01;B06 · M04-06 · 79.0/100 · DEFER**  
**Mechanism:** Đánh giá rare update bằng ảnh hưởng tới truy vấn readout trong tương lai, không chỉ lifetime hay magnitude; estimate read-conditioned survival.  
**Prediction:** Cùng update norm/lifetime, update có read alignment cao quan trọng hơn.  
**Closest work:** N309;P019;P020;P021.  
**Control / metric:** STEPQuant, LRB/BDR, LoReS, random read direction. / Rare retrieval success, state bytes.  
**Falsifier:** Không cải thiện retrieval tail ở 2 models hoặc memory parity không đạt.  
**Feasibility:** Requires recurrent state hooks and single-GPU compatible model; defer if unavailable. Cap 24h; confidence low.


### I04-25 — Rounding variance-bias crossover
**G03-14 · B02;B05 · M04-06 · 79.0/100 · DEFER**  
**Mechanism:** Dự báo stochastic rounding vs RTN từ readout-projected cumulative bias/variance tại fixed inputs, đo nhiều seeds.  
**Prediction:** Unbiased rounding vẫn thua nếu amplified variance lớn hơn squared bias giảm.  
**Closest work:** N309;P015;P021.  
**Control / metric:** P015 rounding, BDR, RTN, identical grid/write interval. / Readout MSE, seed variance.  
**Falsifier:** Không dự báo crossover tốt hơn bit/horizon baseline.  
**Feasibility:** Requires recurrent state hooks and single-GPU compatible model; defer if unavailable. Cap 12h; confidence medium.


### I04-26 — Coupling under token divergence
**G03-15 · B03;B04 · M04-06 · 69.0/100 · DEFER**  
**Mechanism:** Tách interaction KV/state teacher-forced và free-running bằng common random numbers, kiểm tra mediated interaction through token branch.  
**Prediction:** Factorial interaction chỉ tăng khi policy diverges ở long context.  
**Closest work:** P017;P019;P020.  
**Control / metric:** P017, 2×2 factorial fixed prefix, matched bytes. / Interaction contrast, task success.  
**Falsifier:** Không có interaction vượt CI sau metric-nonlinearity control.  
**Feasibility:** Requires recurrent state hooks and single-GPU compatible model; defer if unavailable. Cap 16h; confidence low.


### I04-27 — Bypass eviction based on future read
**G03-16 · B04 · M04-06 · 67.0/100 · DEFER**  
**Mechanism:** Đo giá trị bỏ residual entry theo dự báo read alignment và thời gian đến lần truy vấn; bounded fixed-rank buffer.  
**Prediction:** Same capacity, read-weighted eviction bảo toàn rare retrieval hơn norm.  
**Closest work:** N309;P015;P019;P021.  
**Control / metric:** LRB, full feedback diagnostic, FIFO, norm eviction. / Recall at bytes, update overhead.  
**Falsifier:** Không hơn LRB hoặc write overhead vượt 10%.  
**Feasibility:** Requires recurrent state hooks and single-GPU compatible model; defer if unavailable. Cap 16h; confidence low.


### I04-28 — Rare-event state failure stress distribution
**G03-13 · B01;B06 · M04-06 · 73.0/100 · DEFER**  
**Mechanism:** Tạo synthetic retrieval với frequency × lifetime × query alignment factorial để phân biệt lifetime với rare writes.  
**Prediction:** Lifetime-average metric che giấu tail failure tập trung vào rare relevant writes.  
**Closest work:** N309;P019;P020;P021.  
**Control / metric:** STEPQuant lifetime score, equal update norms, natural long-context. / Worst-decile recall, calibration transfer.  
**Falsifier:** Synthetic effect không xuất hiện ở natural held-out.  
**Feasibility:** Requires recurrent state hooks and single-GPU compatible model; defer if unavailable. Cap 8h; confidence medium.


### I04-29 — FP4 format rotation sign predictor
**G03-17 · A06;D02 · M04-07 · 78.0/100 · DEFER**  
**Mechanism:** Tách scale granularity, saturation, representable nonzero code density và residual alignment; dự báo dấu lợi ích cùng rotation giữa MXFP4/NVFP4.  
**Prediction:** Format-specific saturation/scale penalty predicts sign inversion.  
**Closest work:** N307;P042;P043;P045.  
**Control / metric:** P043 recipes, CHALICE, random/no rotation, same hardware format. / Sign accuracy, ΔNLL, actual bytes.  
**Falsifier:** Không hơn format-only predictor hoặc no verified legal export.  
**Feasibility:** Requires legal format/packer and verified device for real claims; defer. Cap 20h; confidence low.


### I04-30 — Weight-activation marginal resource curves
**G03-18 · D03 · M04-07 · 65.0/100 · SUPPORT_ONLY**  
**Mechanism:** Factorial W/A precision thay đổi độc lập, đo gain per unit runtime resource theo prefill/decode; không claim joint allocation mới.  
**Prediction:** Bottleneck shifts with workload and changes marginal upgrade choice.  
**Closest work:** N310;P042;P043.  
**Control / metric:** P043/N310, uniform W/A, AutoQuantize. / Pareto domination, peak bytes, TTFT/TPOT.  
**Falsifier:** Không có frontier shift beyond repeat variability.  
**Feasibility:** Requires legal format/packer and verified device for real claims; defer. Cap 12h; confidence low.


### I04-31 — Task-success-normalized deployment frontier
**G03-19 · D01;D05 · M04-05 · 69.0/100 · SUPPORT_ONLY**  
**Mechanism:** So P95 time-to-correct-completion với failure censoring, không bỏ timeout; identify ranking reversals compared to tok/s.  
**Prediction:** Some low-bit configurations faster per token but slower per solved task.  
**Closest work:** N310;N311;P048.  
**Control / metric:** P048/N310, BF16, same decoding caps, repeat workloads. / Restricted time, success, P95.  
**Falsifier:** Không đảo rank hoặc không đo real backend.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 12h; confidence low.


### I04-32 — Packed parity failure localization
**G03-20 · D04;D06 · M04-07 · 59.0/100 · SUPPORT_ONLY**  
**Mechanism:** Kiểm tra error introduced by export/reload vs fake quant, isolate scale encoding/padding/layout; portability as validation support.  
**Prediction:** Parity drift concentrated in format conversion rather than math.  
**Closest work:** N310;P042;P043;P044.  
**Control / metric:** Same quant codes across packers; native reference dequant. / Logit max error, NLL, serialized bytes.  
**Falsifier:** Parity within tolerance everywhere or backend unavailable.  
**Feasibility:** Requires legal format/packer and verified device for real claims; defer. Cap 8h; confidence low.


### I04-33 — Budget interpolation failure certificate
**G03-06;G03-03 · A04;A05;E05 · M04-01 · 75.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Hold out entire budget intervals and compare measured frontier curvature to interpolated sensitivity table; choose new calibration anchor only if residual exceeds tolerance.  
**Prediction:** Adaptive anchors outperform evenly spaced MixQuant buckets on unseen budgets with same calibration tokens.  
**Closest work:** N301;N303;N304;N312;N401;P041.  
**Control / metric:** MixQuant v2 plan buckets, equally spaced anchors, per-budget oracle. / Integrated frontier regret.  
**Falsifier:** No improvement over MixQuant at same anchors and cost.  
**Feasibility:** Single-GPU frozen model and offline trace; no custom kernel in screening. Cap 12h; confidence low.


### I04-34 — Delayed-value calibration truncation bound
**G03-07;G03-08 · C01;C06 · M04-03 · 81.0/100 · DEFER_DIAGNOSTIC**  
**Mechanism:** Bound possible advantage error from unresolved terminal reward using bounded reward and fraction of unfinished continuations; prioritize only when intervals allow a sign decision.  
**Prediction:** Short rollout overconfident on long unresolved tasks; interval screening improves harmful-flip precision.  
**Closest work:** N302;P014;P047;P049.  
**Control / metric:** Short greedy, fixed long rollout, same teacher token cap. / Sign precision/coverage, utility.  
**Falsifier:** Intervals mostly uninformative or no utility gain.  
**Feasibility:** Frozen PTQ plus bounded offline rollout; verifier and action parser required. Cap 12h; confidence medium.


## 5. Seven proposed methods
Các file dưới đây là specification riêng. Công thức và assumptions đầy đủ trong folder candidate_proposals; các identities toán không được trình bày như theorem mới.


## M04-01 — Conditional Nonlocal Residual Graph (CNRG)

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



## M04-02 — Packable Granularity Return Envelope (PGRE)

**Pilot 2 / I04-05** · G03-04/03/05 · I04-06/07/09/10/12. Điểm 88/100. 

## Câu hỏi khoa học
N303 cho thấy chi phí tăng granularity toàn cục hiệu quả hơn local 8-bit layer repair ở một chế độ RTN W4 cụ thể. BALANCER đã có gain curve theo rank/bit. Câu hỏi còn lại: có thể dự báo **crossover** giữa global granularity và local correction tại budget thực, ở quantizer mạnh và nhiều regime, trước khi chạy search tốn kém hay không? Không mặc định crossover tồn tại.

## Mô hình toán
W_l kích thước m_l×n_l; với b bits, group g và aligned row packing, C_l(b,g)=m_l ceil(n_l b/8) + m_l ceil(n_l/g)(s_bytes+z_bytes)+padding/header (formula chỉ là estimator cho row packing; phải thay bằng exact pack bytes). B=Σ_l C_l + unquantized tensors + tokenizer excluded consistently; low-rank factors nếu lưu riêng phải thêm r(m_l+n_l)·dtype_bytes và metadata. Nếu merge rồi quantize lại phải đo chất lượng của weight cuối, không tính logical rank là bytes triển khai.

G(B)=min_{g in legal global plans, C≤B} L_dev(g); S(B)=min_{legal selective plans, C≤B} L_dev(s). Δ(B)=G(B)−S(B), dương nghĩa local tốt hơn. Discrete marginal gain η=(L(b)−L(b'))/(C(b')−C(b)) với denominator >0; zero-cost alternatives so loss riêng. Dự báo crossover bằng 3 features fit cal: slope global gần anchor, concentration Gini của positive patch gains, và interaction/saturation ratio từ two-patch check. Fit logistic monotone khi hợp lý hoặc ridge; không chọn threshold bằng test. Nếu score confidence thấp, always-global. Hurdle decision so best baseline measured at comparable bytes. Tách gain curves estimated by cal from exact held-out losses.

Mệnh đề có điều kiện: nếu mọi feasible local sequence có marginal gain per byte ≤u, tổng gain ≤u·ΔB (telescoping). Một global action cost ≤ΔB với gain >uΔB thắng mọi local sequence thuộc assumption. Single-layer restoration không đảm bảo bound u; interaction có thể phá. Test kiểm tra u bằng small exact subsets, không gọi theorem mới.

## Thuật toán
1. W4 and W3 legal grids; build global per-row/g128/g64/g32 (skip unsupported), scale formats consistent. 3 budgets actual bytes chosen from intersection feasible ranges; record slack.
2. Calibrate candidate actions on 64 chunks: global sweep, 8 local patches by module/row blocks, optional BALANCER-compatible correction after checking export. Measure sparse marginal gains and one joint patch subset; use 2nd calibration half to validate prediction. No fractional layer. Same calibration reuse across arms.
3. Fit a small 3-feature crossover rule with only fit budgets/model family; leave budget interval and family out. Choose global or feasible patch allocation; compare against always-global, greedy local, strongest joint rank/bit baseline. Candidate may abstain to global if no evidence; record abstain frequency.
4. Evaluate same integer B upper bound and plot actual (bytes,NLL,task accuracy) Pareto; matched tolerance ≤0.01 bpw or show unmatched frontier explicitly. Test global saturation: g32 vs g64 etc, assess quantizer-specific group legality.

## Chi phí & controls
O((G+P+J)F(n)+solver) for G global candidates, P sampled patches, J joint checks; no full combinatorial sweep except oracle on 6 blocks. Two PTQ backends RTN/GPTQ required; AWQ W4, D2Quant comparable sub-4, BALANCER (actual export), DRQ optional robust baseline. Same quantized masks and all scales/padding. N303 uses interpolation; recreate its logical setting separately as sanity, never report as real pack. P041 and P044 allocation warnings. Evaluate WikiText-2 held-out and held-out C4 chunks, downstream ARC-Easy/HellaSwag subset; use actual bytes and task noninferiority. If low-rank runtime unavailable, label as analysis, no deployment claim. 

Counterexample: budget +100 bytes, global gain 0.2, two local patches individually gain 0.12 each but joint gain 0.05 due redundant errors. Greedy local wrongly predicts 0.24. Or localized unique error gives one patch gain 0.4; always-global then loses. Neither establishes real crossover. Scale rounding/clipping and model dimensions may confound; factorial fix codes and group metadata, then compare full calibrated arms.

## Gate
Cheap: reproduce direction of N303 in at least one RTN setting, inspect storage ledger and 3 legal budgets; if no feasible match, stop. Pilot: local vs global differences exceed paired uncertainty in at least one regime; learned rule reduces held-out oracle regret ≥15% vs always-global and best fixed alternative on two families, ΔNLL ≥0.005 where regret denominator tiny, downstream noninferiority within 1 pp. If no crossover exists, report negative result and prefer global. A rule that always selects global is not novel. 120h cap.
## Ràng buộc chung
Đây là proposal chưa chạy. Không dùng test labels để chọn hyperparameter, teacher hoặc candidate. Dùng split/hash và model revision theo pilot_design.md; BF16 và RTN là sanity, không phải strong baseline duy nhất. Cùng quantized tensor mask, format, calibration tokens, cost cap và feasible bytes; so sánh chênh budget thực, không nội suy fractional layer. Chỉ báo speed khi có packed kernel chạy thật. Pin code/license trước chạy; báo rõ reproduction hay adaptation. Nếu baseline quan trọng không triển khai được, hạ claim hoặc BLOCKED, không thay bằng baseline yếu.



## M04-03 — Signed Execution-Advantage PTQ (SEA-PTQ)

**Pilot 1 / I04-13** · G03-07/08/09 · I04-14/15/16/22/23/34. Điểm 89/100. Working name; not a claim of novelty. 

## Câu hỏi khoa học
OnPTQ estimates discrepancy × branch consequences and uses margin/distribution preservation. Right On Q learns from student trajectories; DPQ selects uncertainty-aware data; CSR uses semantic reward training; FragCal-DC investigates task-targeted calibration. Các hướng đó không đủ để kết luận semantic/action utility PTQ mới. Giả thuyết hẹp: signed terminal execution utility (including helpful quantization changes) at fixed legal code/scales can improve true task success over unsigned dense fidelity **at equal teacher rollout and PTQ cost**. Không bảo toàn mọi quyết định của dense model, cũng không dùng oracle test reward.

## Mô hình toán
Finite-horizon MDP for deterministic mock tools or answer verifier; state s includes prefix/tool state, action a can be canonical complete tool call, not a token. Reward R∈[0,1], terminal exact success. π0=dense, πq=quantized. For policy-dependent future values Q0_t(s,a)=E[R | s,a, continue π0], A0=Q0−V0. Performance difference identity J(πq)−J(π0)=Σ_t E_{s~d_q,t} Σ_a πq(a|s) A0_t(s,a). Finite horizon with absorbing terminal and fixed environment; derivation telescopes V0(s_{t+1})−V0(s_t)+r_t. This is standard RL identity, not novel theorem. Crucial: d_q not d_0; Q0 not actual q continuation; cross-check Qq and occupancy after PTQ refresh. On shared states, positive Δmass to a high-value action improves surrogate, unlike symmetric KL. If approximate advantage error ≤ε on represented actions and unrepresented action mass ≤δ (reward bounded), error in per-state weighted sum bounded by ε+δ (assuming missing A∈[-1,1]); long horizon multiplies bound, no guarantee on unobserved states. Terminal branch without completion: expected Q ∈[wins/K,(wins+unfinished)/K] for empirical bounded outcomes, sampling uncertainty separate via paired bootstrap or confidence sequences. Do not set unfinished success to 0 unless budgeted timeout defines actual failure.

For complete action probability p_q(a|s) exact sum across strings is intractable. Pilot uses a fixed finite **candidate set of complete serialized actions**, teacher-forced logprob normalized within set, plus explicit OTHER mass diagnostic estimated via rollouts. This conditional score is not actual policy probability. Canonicalization groups only same tool name/validated arguments and identical deterministic transition; do not merge mere textual similarity. For free text answer use exact verifier and separate analysis. For top-k token branch use token probabilities and actual continuation, no claim class aggregation exact. Use same branch set across arms. 

Objective for a legal candidate q (frozen base weights; integer code/scale candidates only): L=E_{s in C}[−Σ_a p̃_q(a|s) clip(Â0(s,a),−1,1)]+λ KL(p̃_0||p̃_q)+μ E NLL_anchor. Primary implement cheap **selection**: priority = quantized-vs-dense estimated harmful signed value loss / expected teacher tokens, select state and action pair, reserve 50% generic calibration anchor. Re-run existing weighted GPTQ reconstruction (weighted X Xᵀ with nonnegative state weights) using targeted samples; to actually exploit sign, evaluate candidate clipping/scale code configurations with signed action value on held-out cal states, accept only improvements under anchor guardrail. Weighted Hessian alone does not encode sign; require signed ranking/acceptance, ablate it. No weight gradient training for pilot; optional low-cost QAT later not mixed into PTQ claim.

## Algorithm
1. Build public mock calculator/lookup/CRUD tool environments with synthetic values, disjoint schema families and task templates; known exact terminal state verifier. Also GSM8K train split for reasoning branch development; held-out dev subset from train. Restrict BF16 action success ≥40% on suite as feasibility (not selection by final test).
2. Generate q and dense trajectories, align only exact state (same tool state and prefix). At sampled shared state, take 2–4 competing complete actions from both policies, include failure action if model generated. Use paired seeds, rollout 1→2→4 continuations under same dense policy; optional q continuation diagnostic. Capped horizon and token budgets. Confidence on sign (predeclared fixed checkpoints or anytime-valid intervals); sample unresolved branches only if cap allows. Log helpful, harmful, equivalent and unknown.
3. Choose high harmful-impact states plus anchors at same processed tokens as all controls; candidates: base GPTQ, weighted calibration, legal clip/scale alternatives (≤4 per layer/group or whole model plan); screen using signed objective at cal holdout. For control, unsigned consequence, margin, full OnPTQ-style state selection/refresh and objective as feasible, random, DPQ/RSQ, generic task-targeted calibration. State-only and signed acceptance ablation isolate gain. No custom inference or tool routing.
4. Refresh once from q, replay states under new q, ensure equal teacher-token and optimizer budgets (count every branch, logit evaluation, failed run). Evaluate free-running exact success, harmful vs helpful transitions, length and costs separately. Greedy and temperature 0.7 with 3 paired seeds; same stop rules. For reasoning use answer extraction fixed before evaluation.

## Complexity and risks
N states, A alternatives, K max draws, H max tokens → O(NAKH) generated teacher tokens + candidate scoring forwards, early allocation is bounded not free. Candidate value variance high; common random seeds reduce variance only if covariance positive. Verifier may be biased or reward hacking; parser can misclassify action equivalence. If π0 weak, signed advantage relative to dense continuation may not generalize to q. Control with Qq continuation and separate judge-free exact outcome; no reward labels on final. Bounded support mass and uncertain states report coverage, not silent exclusion. Strong baselines OnPTQ-style adapted text, DPQ, RSQ, FragCal-DC or task-targeted version, GPTQ/AWQ, uniform; OnQ QAT reference separately, same compute if compared causally. If author implementation unavailable label faithful reconstruction uncertainty; gate blocked without credible comparator.

Counterexample: teacher chooses action A (0.7) with value 0, B (0.3) with value 1. q shifts to A=0.4,B=0.6. Dense agreement decreases, success increases by .3. Unsigned preservation can undo beneficial flip. Conversely if continuation q fails after B, dense value estimate is misleading. Need actual free-running evaluation; finite action proxy cannot certify real success.

## Gate
Cheap: ≥200 dev branches across two suites, sign precision against repeated long rollout; must outperform short greedy/margin by ≥0.05 AUPRC for harmful flips or ≥10% relative sign-error reduction at fixed teacher tokens. Pilot: success gain ≥2 pp over best compute-matched comparator on each of two independent model/suite combinations, pooled paired CI lower bound >0 after Holm across 3 pilots; helpful-flip retention noninferior and no >10% token inflation or >1 pp regression on anchor task. If CI inconclusive, no scale; if upper bound <2 pp or strong comparator matches, kill. 120h cap; no external live tools or user private data.
## Ràng buộc chung
Đây là proposal chưa chạy. Không dùng test labels để chọn hyperparameter, teacher hoặc candidate. Dùng split/hash và model revision theo pilot_design.md; BF16 và RTN là sanity, không phải strong baseline duy nhất. Cùng quantized tensor mask, format, calibration tokens, cost cap và feasible bytes; so sánh chênh budget thực, không nội suy fractional layer. Chỉ báo speed khi có packed kernel chạy thật. Pin code/license trước chạy; báo rõ reproduction hay adaptation. Nếu baseline quan trọng không triển khai được, hạ claim hoặc BLOCKED, không thay bằng baseline yếu.



## M04-04 — Occupancy-Calibrated Risk Replay (OCRR)

Deferred · I04-17/18/21 · G03-11/12. OnPTQ already refreshes and measures migration, DPQ targets doubt; not novelty from replay alone.

Mechanism: distinguish conditional harm on fixed state and changes in state occupancy across quantizer updates. For bounded risk r(s), with P_old,P_new state distributions, ΔE[r]=E_new[r_new−r_old]+(E_new−E_old)[r_old]. Exact identity only if r_old definable on new support. Use bounded state-cluster proxies and report uncovered mass δ; risk estimate error ≤δ (risk in [0,1]) on unsupported cells, plus aggregation bias. Density ratios clip at c=4 chosen dev; variance and bias report. For DPQ abstention use risk-coverage curve under frozen thresholds, not ECE alone.

Algorithm: build frozen state encoder with features (tool stage, margin, length, task), fit calibration clusters; after each legal PTQ refresh, split risk into within-cluster vs occupancy components. Select replay reservoir by occupancy surprise × uncertainty in signed harm, balanced with generic anchors; reserve 25% old high-risk states, 25% new risk, 50% uniform. Fit on 2 refresh rounds; compare latest-only OnPTQ, FIFO, uniform reservoir, same 256 selected states and 50k teacher tokens; test held-out tool schemas and SQuAD2 dev split reserved from train/validation separation; threshold fixed from cal. O(Nd+N log k) clustering/selection plus same rollout cost; avoid high-dimensional density estimation. Counterexample: embedding cluster conflates different semantic states, occupancy appears stable although risk rises; random reservoir can win. Require reduction in worst-round harm ≥10% and AURC noninferior; if no migration beyond seed, kill. 16h initial diagnostic (not allocated in Week1); if novelty overlaps OnPTQ Appendix D.4 after full audit, defer permanently. No runtime overhead claim.
## Ràng buộc chung
Đây là proposal chưa chạy. Không dùng test labels để chọn hyperparameter, teacher hoặc candidate. Dùng split/hash và model revision theo pilot_design.md; BF16 và RTN là sanity, không phải strong baseline duy nhất. Cùng quantized tensor mask, format, calibration tokens, cost cap và feasible bytes; so sánh chênh budget thực, không nội suy fractional layer. Chỉ báo speed khi có packed kernel chạy thật. Pin code/license trước chạy; báo rõ reproduction hay adaptation. Nếu baseline quan trọng không triển khai được, hạ claim hoặc BLOCKED, không thay bằng baseline yếu.



## M04-05 — Continuation-Value Calibration (CVC)

Deferred · I04-19/20/31 · G03-10/19. Distinguish correct stopping vs token inflation; P048 already establishes inflation and mitigation; OnQ has length schedule. Not a claim that optimizing length is new.

Let τ be stopping time, success Y∈{0,1}, capped T. Expected consumed tokens E[min(τ,T)]=Σ_{t=0}^{T−1} Pr(τ>t). Competing hazards h_c(t),h_w(t) for correct/wrong completion conditional on survival. Failure/truncation counted as failure; report restricted mean tokens, total tokens / number successes (∞ if zero), success. Define V_continue(s)=E[Y−λ remaining tokens|continue], V_stop(s)=verified correctness if an answer can already be extracted. Advantage Δ=V_continue−V_stop. Select calibration states where quantized stop action differs and signed Δ confidently large. Not all models have explicit EOS or parsable intermediate answer: only eligible states, report coverage. No test oracle; use train answers.

Pseudocode: log greedy + sampled Qwen3-4B and Llama-3.2-3B-Instruct trajectories on GSM8K train, hold out MATH/ARC dev; freeze extraction. At 2 checkpoints per task evaluate stopping if answer extractable, otherwise branch continue with same token cap. Fit nonnegative targeted calibration weights, then legal q candidate selection with objective E[Y]−λE[tokens]/T, λ∈{0,0.05,0.1} dev only. Compare generic calibration, length-only, OnPTQ-style, P048 decoding/QAT (separate cost). Keep BF16 success/length anchor, same sampling; bootstrap by task, not token; p95 latency only real backend. O(NKH) rollout tokens; 24h alternative cap, not Week1 allocated. Counterexample: short model fails early; mean tokens falls but tokens/success increases. Gate ≥10% tokens/correct solve reduction with success lower CI above −1 pp; if no gain vs P048 controls, stop. Beware reasoning models using different chat templates; test on matched within model, never compare raw tokens across tokenizers.
## Ràng buộc chung
Đây là proposal chưa chạy. Không dùng test labels để chọn hyperparameter, teacher hoặc candidate. Dùng split/hash và model revision theo pilot_design.md; BF16 và RTN là sanity, không phải strong baseline duy nhất. Cùng quantized tensor mask, format, calibration tokens, cost cap và feasible bytes; so sánh chênh budget thực, không nội suy fractional layer. Chỉ báo speed khi có packed kernel chạy thật. Pin code/license trước chạy; báo rõ reproduction hay adaptation. Nếu baseline quan trọng không triển khai được, hạ claim hoặc BLOCKED, không thay bằng baseline yếu.



## M04-06 — Read-Conditioned Rare-Write Retention (RCRR)

Deferred · I04-24/25/26/27/28 · G03-13–16. STEPQuant lifetime/read-row, LoReS, joint KV/state, LRB/BDR are strong prior; read-conditioned rare events might already overlap key-row fitting. No novelty clearance.

Fixed-input linearization e_t=J_t e_{t−1}+ε_t, δy_T≈Σ_{k≤T} H_T Φ_(T,k) ε_k. For write k define S_k=E_{future read t}[||H_t Φ_(t,k) ε_k||² | rare relevant write], estimated with query-alignment traces at calibration and bounded horizon. Lifetime-only proxy ignores read direction. In simplified linear state with fixed J, unbiased independent rounding has Var δy=Σ HΦ Cov ε ΦᵀHᵀ; RTN squared bias can dominate or stochastic variance can dominate. Cross terms if correlated; no guarantee in free-running. Compare equal lifetime and norm, vary alignment. 

Algorithm: instrument recurrent state write/read with frozen input in single GPU Qwen hybrid or gated delta-rule supported checkpoint; verify model state hooks and layout. Factorial rare frequency × retention horizon {128,512,2048} × query alignment; paired retrieval synthetic plus public RULER/needle dev and disjoint natural long context; 3 seeds. Calculate expected read scores on train traces, fit cheap static row weights or bounded residual cache eviction; don't use future reads at inference. At write time score estimated from past query distribution, not actual future. Allocate rank/byte with same state group, write frequency and metadata; compare STEPQuant, LoReS, LRB/BDR, RTN, stochastic rounding, full state FP control; 2×2 KV/state factorial at matched memory only as follow-up. Cache eviction O(k) or O(log k) and state profiling O(Td²) if exact Jacobian, avoid explicit full J; use JVP and rank projection. If single GPU unsupported or no license, blocked. Counterexample: long lifetime update in nullspace of all future reads is irrelevant; unpredictable future read makes offline alignment estimate fail. Kill if retrieval tail not +2 pp on two held-out families at same state bytes and NLL noninferior, or overhead >10% measured; 24h standalone diagnostic cap, no Week1 allocation. Need actual state buffer serialized/runtime bytes separate from weight, no joint benefit claim from fake state.
## Ràng buộc chung
Đây là proposal chưa chạy. Không dùng test labels để chọn hyperparameter, teacher hoặc candidate. Dùng split/hash và model revision theo pilot_design.md; BF16 và RTN là sanity, không phải strong baseline duy nhất. Cùng quantized tensor mask, format, calibration tokens, cost cap và feasible bytes; so sánh chênh budget thực, không nội suy fractional layer. Chỉ báo speed khi có packed kernel chạy thật. Pin code/license trước chạy; báo rõ reproduction hay adaptation. Nếu baseline quan trọng không triển khai được, hạ claim hoặc BLOCKED, không thay bằng baseline yếu.



## M04-07 — Format-Dependent Rotation Sign Test (FDRS)

Deferred engineering/science hybrid · I04-29/30/32 · G03-17–20. P043 (HTML blocked), CHALICE, Replay the Curvature, HARP, FPTQuant occupy legal code, scale and transform. Format-specific sign prediction only, not another rotation method.

For legal quantizer Q_f with scale and codebook rules f, rotation R orthogonal, residual E_f(R)=Q_f(W R)Rᵀ−W; activation counterpart must use consistent function-preserving inverse. At fixed X, D_f(R)=tr(E_f(R) Σ_X E_f(R)ᵀ). Separate scale encoding error via oracle float scale (diagnostic illegal), saturation and residual alignment using factorial with legal packed scale/code; sign of gain Δ_f=D_f(I)−D_f(R). Fit sign predictor from scale error, saturation fraction and covariance-weighted residual on cal, test on unseen layer/family; compare format-only and MSE. If rotation shifts activation and W together, FP output equivalence test precedes quantization. 

Pseudocode: verify GPU SKU/backends and formats; sample 8 linear layers across two checkpoints; no-rotation/Hadamard/structured rotation with identical group constraints; compare format-specific official recipe P043 (read full source first), CHALICE and scale search; measure exact code parity and serialized bytes; export/reload and compare logit error vs native dequant reference, timing with warmups 5×20 repetitions across batch 1/8 and 512/2048 context. Train feature predictor cal, lock before held-out. O(F·R·L·n·d) operations plus kernels, not assumed GPU native. If no legal format support, only simulation science; no speed claim. Counterexample: rotation reduces peak but introduces scale quantization error at block boundaries; D_f can rise. Kill if sign predictor not ≥0.05 better balanced accuracy than format-only, or hardware unavailable for deployment objective. 20h optional diagnostic, no Week1 allocation. D03/19/20 remain support-only, not independent paper candidates.
## Ràng buộc chung
Đây là proposal chưa chạy. Không dùng test labels để chọn hyperparameter, teacher hoặc candidate. Dùng split/hash và model revision theo pilot_design.md; BF16 và RTN là sanity, không phải strong baseline duy nhất. Cùng quantized tensor mask, format, calibration tokens, cost cap và feasible bytes; so sánh chênh budget thực, không nội suy fractional layer. Chỉ báo speed khi có packed kernel chạy thật. Pin code/license trước chạy; báo rõ reproduction hay adaptation. Nếu baseline quan trọng không triển khai được, hạ claim hoặc BLOCKED, không thay bằng baseline yếu.



## 6. Pilot protocol and resource plan
### Pilot design — NOT EXECUTED

## 1. Design freeze provisoire và admission
Chỉ 3 pilot candidate, không chọn main/backup; ước tính 120 GPU-hours/candidate là ceiling, không cộng cap của mọi ý tưởng. Chủ dự án phải yêu cầu Bước 5 trước bất kỳ GPU nào. Xác minh provider, permission, exact GPU SKU, VRAM, CUDA, quota/reset, single-account concurrency, model/data license, repo commits, dependencies, and official reproduction. Không dùng distributed across accounts. Nếu 30 tài khoản không thực sự có quyền chạy, hạ budget hoặc BLOCKED.

## 2. Dữ liệu và model
- A pilots: Qwen3-1.7B và Llama-3.2-3B (base; gating/license check). Scale only if pass: Qwen3-8B and Llama-3.1-8B (base). C pilot: Qwen3-4B and Llama-3.2-3B-Instruct; force same within-model chat template, Qwen thinking disabled if supported and recorded. If a checkpoint fails license or compatibility, alternative family only with logged amendment before results; no silent substitution. Record exact HF SHA/tokenizer and no external calls for tools. Do not pool tokenizer-level raw NLL across families.
- Calibration A: C4 English train, 128 non-overlapping 512-token chunks (64 fit, 32 candidate-select, 32 calibration sanity); dev separate C4 validation documents 128×512; secondary dev held-out WikiText-2 validation and 200 examples each ARC-Easy/HellaSwag from non-test split, subject to dataset terms. Hash text and document IDs; deduplicate near duplicates with normalized text/MinHash. Fixed sample order and truncation. Final C4 reserved disjoint validation documents and WikiText-2 test, downstream reserved test/validation as applicable: lock manifests in Step 5 before any tuning, do not look at final in pilot.
- C: synthetic deterministic mock lookup/calculator/inventory tools; generated train 600 tasks across 6 templates and schemas, dev 400 across 2 disjoint template families with new keys/values; reserve 800 across 4 unseen schema/template families for final. Seeds train 101, dev 202, final 303; hash canonical state/action, no live tools. GSM8K train split seeded 600 cal, 400 dev; GSM8K test locked; add second reasoning domain only if license and no overlap (MATH held-out split). Calibration state selection uses train utility labels only. Prompt wording, fewshot examples and verifier frozen. BF16 ≥40% on dev for meaningful C branch analysis; if fails, report feasibility no-go rather than changing tasks based on held-out scores. Stratify 200+ branch pairs by harmful/helpful/equivalent; naturally occurring prevalence must be reweighted or reported separately. Do not oversample and then report unweighted deployment rates.
- Seed 42 data split (A), 11/23/37 sampling/calibration where relevant. Independent unit=document for NLL, prompt/template-family cluster for tool tasks, prompt for math; do not count tokens as independent. Use paired bootstrap (10k replicates), report point estimate, 95% CI, per-family results; Holm adjustment for 3 primary hypotheses at scale admission, avoid selecting on p alone. Early screening thresholds are engineering stop decisions, not confirmatory hypothesis tests; no multiplicity claims across diagnostic ideas. Report failed runs, missingness, confidence and absolute effect. Need pilot variance to estimate power; 400 paired examples at discordant fraction .2 gives approx SE sqrt(.2/400)=2.24 pp, so 2 pp can be inconclusive; 2 pp is practical target, NOT guaranteed significant. At scale precompute sample size from observed discordance and predeclared target; no post-hoc power justification.

## 3. Budget and controls
W-only initial INT3/4, identical BF16 activations/KV and protected mask; INT2 stress only if no collapse. Quantizers legal grid (GPTQ/AWQ/RTN) matched group/scales; if scope changes to W/A or state, report separate table. Exact serialized model weight+metadata bytes including unquantized weights, scales, zero points, padding, low-rank factors; runtime peak separately. Compare intersection of feasible budgets, aim ≤0.01 bpw mismatch, otherwise Pareto only. No fake speed. Calibration wall time, tokens, number of forward/backward calls, generated teacher tokens, peak VRAM logged. Use common quantized tensor scope; all candidate forward counts incl profiling and rejected proposals. C cap same teacher tokens (50k cheap, 200k pilot per model/arm; actual throughput may force lower shared cap before comparison), same selected train tokens 65,536 and calibration method. No tuning on final test.

## 4. Candidate-specific experiment matrix

### E04-P1 — SEA-PTQ (M04-03)
- Cheap 12h = 2 models × 3 independent jobs × 2h max. Check verifier, dense competence, ≥200 branches, short greedy vs stochastic longer rollout; signed vs unsigned score, common seeds, interval coverage. Primary cheap criterion sign AUPRC +0.05 or sign error −10% relative. No signal → KILL.
- Pilot 36h = 2 models × 6 jobs × 3h max (some jobs contain controls, each ≤3h), compare GPTQ uniform, margin, OnPTQ-style, consequence-only, DPQ/RSQ-style, signed candidate selection. FragCal-DC task-targeted data control mandatory audit, run if applicable; if not fit cap, drop exploratory variant, not strong comparator. Signed acceptance vs state-only ablation. Task success primary; helpful retention, harmful flip rate, tokens/success secondary. Matched 65,536 calibration tokens and teacher tokens; legal code/scale candidates. If no credible OnPTQ adaptation and FragCal-DC control, BLOCKED for novelty rather than substitute RTN. Gate per method: ≥2 pp gain across 2 independent model/suite combinations, positive pooled corrected paired CI, anchor task −1 pp noninferiority and inflation ≤10%. Otherwise inconclusive/no-scale; upper CI <2 pp or baseline match kill.
- Conditional expansion 72h = 2 models × 6 jobs × 6h max; larger family checkpoint only after stage gate and explicit Bước 5 authorization. Repeat seeds, alternate dev schema, include exact task outcome and parity. Not allocated to final test.

### E04-P2 — PGRE (M04-02)
- Cheap 12h = 2 models × 3 × 2h; exact pack ledger, RTN per-row vs g128 vs matched whole-module repair; global g64/g32 if legal. Estimate byte mismatch and 6-block oracle (20 configs); if no feasible bytes or N303 sanity fails, inspect once before stop.
- Pilot 36h = 2 models × 6 × 3h; GPTQ grid W3/W4, 3 budgets, matched global granularity, greedy local, oracle local, BALANCER-compatible rank/bit if legal (compare same real storage or explicitly mark diagnostic). Fit 3-feature crossover rule on cal only; held-out budget interval and model, compare always-global, best fixed strategy, scalar budget search. Primary normalized regret vs best legal tested set; exact oracle only for fully enumerated subsets. ≥15% reduction on two families and ≥0.005 nats/token if denominator tiny; task noninferiority within 1 pp. No observed crossover = scientific negative and no method scale; missing pack parity/strong control = BLOCKED.
- Conditional expansion 72h = 2 × 6 × 6h; larger checkpoints, one extra legal PTQ backend, held-out dev budgets, repeat seed. No custom kernel planned.

### E04-P3 — CNRG (M04-01)
- Cheap 12h = 2 × 3 × 2h; 6 equal-size blocks, 2 anchors, 8 adjacent and 8 far pairs stratified where possible, exact vector contrast vs loss-only contrast, compare direct/JVP and noise floor, 20 legal plans exact enum. Need ≥10% normalized held-out prediction error reduction vs additive; otherwise KILL.
- Pilot 36h = 2 × 6 × 3h; 8 blocks if 70 feasible combos fit, two memory budgets; split far/gap and entire plans. CASA-style, CoopQ/SPQE, MixQuant v2, direct random swap, scalar MCKP, residual graph; equal profiling+evaluation forward budget. Primary oracle regret relative to strongest same-query baseline; ≥15% improvement and absolute threshold where near-zero; all comparisons use same base quantizer and candidates. Compare full output contrast vs projected, adjacency and random edges. If no true novelty beyond SPQE, KILL even if metric improves; code absent or faithful adaptation unverified → BLOCKED.
- Conditional expansion 72h = 2 × 6 × 6h; scale to 8B families only if cheap and pilot pass. Nonlocal residual must transfer to dev domain/second family, not just training plans. No full L² profiling. 

The matrices are job ceilings, not measured times; jobs may combine multiple arms with shared cache. On admission, split into concrete config rows after smoke timings; total per tier must remain bounded. If 3h insufficient for all mandatory baselines, reduce sample size symmetrically or report INCONCLUSIVE; never skip strongest control to finish on time. 6h ceiling still requires checkpoint/resume and account-local time.

## 5. Week 1 allocation — theoretical, not booked
| Bucket | Accounts (aliases only) | Cap h | Used h |
|---|---|---:|---:|
| Shared baselines (BF16, RTN, GPTQ/AWQ etc) | 01–06 | 180 | 0 |
| P1 SEA-PTQ | 07–10 | 120 | 0 |
| P2 PGRE | 11–14 | 120 | 0 |
| P3 CNRG | 15–18 | 120 | 0 |
| Discovery (after gate, not automatic) | 19–22 | 120 | 0 |
| Prototype (after gate, not automatic) | 23–24 | 60 | 0 |
| Reserve | 25–30 | 180 | 0 |
| Total | 30 | 900 | 0 |

Each 4-account group: 120h across accounts ≤30h each; tier 12+36+72=120. Assign per-account sequential jobs only after actual quota verification; no assumption 4 jobs simultaneously. Week 2/3 unchanged from GPU_AND_EXPERIMENT_PROTOCOL (900 each; 2,160 main +540 reserve over 3 weeks). Discovery/prototype are conditional and not assigned to deferred candidates. Stop unused compute rather than fill quota. Day-5 selection needs evidence on two model or dataset groups; if no candidate meets thresholds, NO-GO or one preregistered revision, not automatic promotion. Main/backup only at Step 6.


## 7. Novelty audit — source ledger
Các nguồn bên dưới là primary public sources và selected sections, không phải bằng chứng tái lập. URLs trong source_audit.csv; các paper ID cũ truy vết trong Step01/03.


### N301 — CASA
2026-09-22 v1 (prior metadata) · arXiv preprint  
Source: [https://arxiv.org/html/2609.25916](https://arxiv.org/html/2609.25916)  
Read: §4.2 acceptance, §6 limitations, appendix headings.  
Evidence: Adjacency proxy screens swaps; real calibration loss accepts. Nonlocal/high-order limitation explicit.  
Decision: M04-01 must beat same-query CASA and direct swaps; not claim cross-layer search new.


### N302 — OnPTQ
2026-09-29 v1 (prior metadata) · arXiv preprint  
Source: [https://arxiv.org/html/2609.36828](https://arxiv.org/html/2609.36828)  
Read: §4 headings, §5 table, App D.5 Table 9 and E.  
Evidence: Fixed-prefix controls include consequence-only; short greedy rollout limitation explicit.  
Decision: M04-03 signed execution value not dense imitation; M04-04 refresh is mandatory control.


### P041 — Where Compression Hurts
2026-12-02 (prior metadata) · arXiv preprint  
Source: [https://arxiv.org/html/2612.03270](https://arxiv.org/html/2612.03270)  
Read: §5.3–5.6 selected passages, Table 3.  
Evidence: Tangent interference differs by architecture; low-bit stress test in ResNet-18, allocation validation vision models.  
Decision: Do not extrapolate to LLM; compare exact isolated and nonlinear residual at legal grid.


### N303 — Quantization Damage
2026-09-01 (prior metadata) · arXiv preprint  
Source: [https://arxiv.org/html/2609.01587](https://arxiv.org/html/2609.01587)  
Read: §4–5, Table 1, App G excerpt.  
Evidence: At +0.146 effective bpw, group-128 RTN beat interpolated best local 8-bit repair on 8 compatible models.  
Decision: M04-02 needs actual integer storage, stronger quantizers and global saturation regime; otherwise no-go.


### N304 — MixQuant
v2 2026-12-01 · arXiv preprint  
Source: [https://arxiv.org/html/2607.23047](https://arxiv.org/html/2607.23047)  
Read: §4.1–4.3 and evaluation headings.  
Evidence: Mean-field marginalization of upstream plans, budget buckets for params, low-bit tail regularization.  
Decision: G03-06 narrowed: conditional held-out swap residual, not low-bit count penalty or plan buckets.


### P013 — DRQ
2026-10-08 v1 (prior metadata) · arXiv preprint  
Source: [https://arxiv.org/html/2610.11226](https://arxiv.org/html/2610.11226)  
Read: §3.3 algorithm, §3.2 heading.  
Evidence: Worst-direction robust refinement modifies integer codes without changing grid.  
Decision: Compare DRQ for domain transfer; no generic DRO novelty.


### P010 — TWLA
2026-06-12 arXiv; ICML 2026 · ICML proceedings corroborated  
Source: [https://arxiv.org/html/2606.13054](https://arxiv.org/html/2606.13054)  
Read: §3.3 selected formula, §3.4 heading; proceedings abstract.  
Evidence: Ternary codebook shaping and adjacent activation interaction cost.  
Decision: Do not use ternary activation results as direct W-only baseline; compare overlap.


### N305 — DPQ
2026-08-21 (prior metadata) · Findings EMNLP 2026  
Source: [https://arxiv.org/html/2608.21019](https://arxiv.org/html/2608.21019)  
Read: Abstract/proceedings, §3–5 headings.  
Evidence: Target-specific doubt-based calibration mixture preserves confidence/margins.  
Decision: M04-04 requires held-out coverage/risk, not generic uncertainty selection.


### N308 — BALANCER
2026 · IJCAI proceedings  
Source: [https://ijcai.org/proceedings/2026/475](https://ijcai.org/proceedings/2026/475)  
Read: Overview, §4.2–4.5 and Tables 3–5 selected passages.  
Evidence: Global allocation of rank and bits with metadata accounting and reconstructed checkpoint claim.  
Decision: M04-02 must compare actual stored/exported formats, not claim gain curves new.


### N401 — CoopQ (formerly IMPQ)
v2 2025-12-12; Findings ACL 2026 · ACL proceedings; arXiv version checked  
Source: [https://arxiv.org/html/2509.15455](https://arxiv.org/html/2509.15455)  
Read: Abstract, Methods and ablation headings.  
Evidence: SPQE estimates Shapley layer sensitivities/interactions and binary quadratic allocation; nonlocal interaction already occupied.  
Decision: Major threat M04-01, reduce novelty score; conditional residual/uncertainty and query-matched regret only. IMPQ v1 same arXiv ID, not separate work.


### N402 — Calibrating LLMs with Semantic-level Reward (CSR)
v3 2026-11-22 · arXiv preprint (venue not independently verified)  
Source: [https://arxiv.org/html/2605.15588](https://arxiv.org/html/2605.15588)  
Read: Abstract, §4, App D headings.  
Evidence: Semantic reward training exists, not equivalent to frozen-weight legal PTQ.  
Decision: M04-03 claim limited to PTQ action value vs unsigned preservation; semantic reward itself occupied.


### N403 — When Calibration Data Matter in Sub-4-Bit Language Model Quantization
2026-11 (exact revision not checked) · arXiv HTML; venue unverified here  
Source: [https://arxiv.org/html/2611.11079](https://arxiv.org/html/2611.11079)  
Read: §4–6 and App D–F headings only.  
Evidence: Study explicitly examines functional regimes, answer-designation controls, transfer and calibration sensitivity.  
Decision: Must audit FragCal-DC and compare task-aware data selection; no universal claim that targeted calibration is novel.


### P020 — STEPQuant
2026-09-29 (prior metadata) · arXiv preprint  
Source: [https://arxiv.org/html/2609.38169](https://arxiv.org/html/2609.38169)  
Read: §3–4 headings and scope.  
Evidence: Lifetime-aware bit allocation plus key-row dual-axis fitting already proposed.  
Decision: M04-06 read-conditioned rare events only; audit kernel before execution.


### P021 — Preserving Updates
2026-10-11 (prior metadata) · arXiv preprint  
Source: [https://arxiv.org/html/2610.15709](https://arxiv.org/html/2610.15709)  
Read: §3.2 selected text.  
Evidence: BDR corrects reversed writes only above threshold; tiny updates may overshoot.  
Decision: Compare BDR/LRB; not simply preserve direction.


### P014 — Right On Q
2026-10-21 (prior metadata) · arXiv preprint  
Source: [https://arxiv.org/html/2610.29378](https://arxiv.org/html/2610.29378)  
Read: §3 headings.  
Evidence: Student-generated prefixes, dynamic KL, response length schedule.  
Decision: QAT cost upper reference only unless matched training budget.


### P048 — Token inflation
2026 · EMNLP proceedings  
Source: [https://aclanthology.org/2026.emnlp-main.2059/](https://aclanthology.org/2026.emnlp-main.2059/)  
Read: Abstract.  
Evidence: Quantization may raise reasoning tokens despite accuracy preservation; QAT promising.  
Decision: M04-05 isolate competing stopping outcomes, include cost of failures.


### P043 — MXFP4 for LLM inference
2026-11-24 (prior metadata) · arXiv preprint  
Source: [https://arxiv.org/html/2611.32873](https://arxiv.org/html/2611.32873)  
Read: HTML failed; Step03 selected PDF pages 1/6 and §4.4–4.6 carried only.  
Evidence: Format-specific interactions in prior audit; not independently reopened here.  
Decision: M04-07 remains blocked pending version, exact grid and runtime.


### N404 — D2Quant
2026-02 (exact revision unverified) · arXiv; repo claims NeurIPS 2026  
Source: [https://arxiv.org/abs/2602.02546](https://arxiv.org/abs/2602.02546)  
Read: Abstract and repo root.  
Evidence: Recent sub-4-bit weight-only method, built on GPTQ/GPTAQ/QuaRot per repo.  
Decision: Strong sub-4-bit baseline if code and comparable grid accessible.


### Repository audit

- Q401 GPTQ: [https://github.com/IST-DASLab/gptq](https://github.com/IST-DASLab/gptq); Llama/OPT reference code; old torch dependencies. Qwen port not validated. LICENSE file visible; exact terms not rechecked; unpinned, not run.

- Q402 AWQ: [https://github.com/mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq); Explicit fake vs real flow; W4g128 example; W2/3 hardware not assumed. MIT label visible; unpinned, not run.

- Q403 TWLA: [https://github.com/Kishon-zzx/TWLA](https://github.com/Kishon-zzx/TWLA); Examples request 4 GPUs; cannot assume distributed accounts. W1.58A4 differs from W-only. Not verified; unpinned, not run.

- Q404 BALANCER: [https://github.com/sinuofan/IJCAI2026-BALANCER](https://github.com/sinuofan/IJCAI2026-BALANCER); Official link from proceedings; check how reconstructed weights stored, bytes vs logical budget. License not visible in reviewed excerpt; unpinned, not run.

- Q405 D2Quant: [https://github.com/XIANGLONGYAN/D2Quant](https://github.com/XIANGLONGYAN/D2Quant); Recent baseline lead; pin submodules and verify actual pack format. Not verified; unpinned, not run.


## 8. Rejection log
Không tính các hướng sau vào 34 hypotheses được giữ. Một số diagnostics trong 34 là thành phần kiểm chứng proposal, không phải 34 paper ideas độc lập. 

| ID | Rejected / merged idea | Reason / evidence | Disposition |
|---|---|---|---|
| X04-01 | Generic function-space Fisher loss | P041/P002 đã bao phủ; chỉ giữ validity/regret test | reject standalone |
| X04-02 | All-pair Shapley graph with quadratic allocation | N401 CoopQ v2 đã trực tiếp làm | reject; M04-01 conditional residual only |
| X04-03 | Adjacent interaction mixed precision | CASA / TWLA ILA-AMP | reject |
| X04-04 | Global mean-field plan sensitivity | MixQuant v2 §4.1–4.2 | reject |
| X04-05 | Penalize low-bit assignments | MixQuant v2 §4.3 | reject |
| X04-06 | Rank + bits global gain curves | BALANCER | reject; M04-02 crossover only |
| X04-07 | Generic rotation + low-rank repair | FPTQuant/WUSH/P008/BALANCER | reject combination |
| X04-08 | Worst-direction robust reconstruction | DRQ | reject |
| X04-09 | Token entropy/margin weighting | RSQ/DPQ/OnPTQ | reject |
| X04-10 | Counterfactual greedy rollout risk | OnPTQ | reject |
| X04-11 | Student-generated QAT trajectories | Right On Q | reject |
| X04-12 | Semantic reward as such | CSR | reject; M04-03 legal PTQ and signed utility only |
| X04-13 | Generic target-aware calibration | DPQ/FragCal-DC | reject |
| X04-14 | State precision proportional to lifetime | STEPQuant | reject |
| X04-15 | Small-update residual bypass/direction | LRB/BDR | reject |
| X04-16 | Joint KV/state general allocation | P017 | reject |
| X04-17 | Generic stochastic rounding | P015/P021 | reject |
| X04-18 | FP4 code/scale search | CHALICE/P043/P045 | reject |
| X04-19 | Energy optimized scheduler | No power instrumentation verified | defer D04 |
| X04-20 | MoE/diffusion/world model unified method | E01–E06 deferred; insufficient audit and scope | defer |
| X04-21 | Each budget/bit/model as new hypothesis | Same mechanism; no independent prediction | merge into controls |

Stop criteria in registry are provisional falsifiers. No rejected hypothesis was experimentally refuted here: rejection means literature overlap, poor identifiability, or feasibility.


## 9. Gate, blockers and next action
- Bước 4 deliverables complete structurally; gate CONDITIONAL, not PASS. 34 untested hypotheses, 7 proposed methods, 3 pilot designs, no independent empirical results. The 34 include distinct diagnostic hypotheses grouped under 7 methods; not claims of 34 unique new methods.
- Original archive verified; text sources ingested and core docs/linked sections consulted; historical duplicate PDFs/XLSX not exhaustively visually reread, nor each prior review audited line by line. Previous steps' claims not treated as verified results. Prior 61 index-only entries remain.
- 18 literature audit records including 17 live primary source checks (P043 HTML failed), 5 repo pages; depth uneven. Selected sections only, not comprehensive full-text/appendix or proof audit. No verified full-text/official code for several closest methods; no claim of absence of prior work. CoopQ and FragCal-DC/CSR threaten novelty. Need read full CoopQ/SPQE and OnPTQ, FragCal-DC, BALANCER implementation and deployment representation before experiments. Version/date carried where marked, repo claims not independently validated venue. Code commits/licenses not pinned; no execution. P043 carried from Step03. 
- 30 accounts / 96GB / 30h are user-declared, provider and execution access unverified. Zero GPU-hours. No actual model/dataset hashes or tested backend; proposed models, splits and thresholds are researcher decisions and must be frozen and verified on admission. Actual latency/memory unsupported until real export. No guarantee paper acceptance or novelty.
- 34 scoring values are subjective prioritization; not measured probabilities or results. C utility proxy conditional on candidate actions, not exact full policy probabilities; C verifier and finite action support may limit generalization. A graph may duplicate CoopQ; global granularity may win everywhere. B and D not selected because instrumentation and overlap; no definitive inference of inferiority.
- Gate to Step5: explicit user request, verified compute, legal models/datasets, code commits/license, strongest comparators or transparent BLOCKED, concrete experiment registry and data hashes, smoke tests before expensive jobs. No Step5 started.


## 10. Files produced and handoff
- 04_Research_Ideas.md/pdf; hypothesis_registry.json; idea_ranking.csv/xlsx; ranking_sensitivity.csv.
- candidate_proposals/ (7 method specifications + README); pilot_design.md and pilot_registry.csv.
- source_audit.csv, repository_audit.csv, raw_evidence/access_log.md; rejection_log.md, limitations.md.
- Updated live state/readme/prompt/handoff, previous mutable files archived V6.1. Manifest SHA-256 verification and cumulative ZIP.
**Stop here. No Bước 5 execution, no selected main candidate.**
