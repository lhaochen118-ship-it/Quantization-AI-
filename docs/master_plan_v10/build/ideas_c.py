from ideas_a import I, IDEAS

I(id="C-01", name="Đuôi sai số score: thước đo đúng cho lượng tử K", label="[VSF] cơ chế + [PRE] lẫn lộn + [PM] thước đo",
  problem="KV quantizer được so bằng MSE; sigma-delta K sụp dù sd score chỉ tăng 1,5–3×.", importance="Thước đo sai ⇒ chọn phương pháp sai.",
  root="softmax khuếch đại sai số dương lớn theo hàm mũ.", insight="Báo cáo q99.9 và max dương của q·δk/√d theo vị trí, và TV của attention.",
  hyp="H-C1 (đã chỉnh sau D-KTAIL): thứ hạng ΔNLL giữa các KV quantizer được dự đoán bởi TV/KL của attention tốt hơn MSE; đuôi score (p99.9) đúng cho quantizer không thiên lệch nhưng SAI cho quantizer thiên lệch (D-KTAIL K3: clip có sd/p99.9 thấp hơn per-channel nhưng TV 0,109 so với 0,088 và ΔNLL +0,075 so với +0,052).",
  mech="Thu thập trên 3 mô hình, 10 quantizer (tok, chan, KIVI, TurboQuant, E8 nếu có, sd, shrink...).", math="§II.5.3; Pareto ⇒ max ~ N^{1/α}.",
  prior="Jensen bias 2605.26266 (bậc hai), AATC (nhiễu trắng). Chưa thấy thước đo đuôi.", why="Cơ chế đã xác minh [VSF] (KV_SD_MECHANISM).",
  fail="MSE và đuôi tương quan quá mạnh giữa các quantizer thực tế.", exp="E11.", feas="Cao.", cost="khoảng 12 GPU-h.",
  yes="Khung đánh giá KV mới.", no="—", neurips="Trung bình (thành phần bài KV).", links="C-02, C-03", score=(4, 3, 5, 4, 5))

I(id="C-02", name="Luật độ dài attention N*_attn(b) với distractor điều khiển", label="[HYP]",
  problem="Lượng tử KV kéo vách đá độ dài vào trong, chưa có luật.", importance="Chọn bit KV theo độ dài ngữ cảnh.",
  root="max của N nhiễu score ≈ σ_s√(2 ln N).", insight="Điều khiển số distractor N hiệu dụng (không phải độ dài thô — 2611.04169).",
  hyp="H-C2: ln N*_attn tăng ≈ 4× mỗi bit K (từ 2 lên 3 lên 4) với quantizer Gauss-like; với quantizer đuôi nặng thì tăng chậm hơn.",
  mech="NIAH tổng hợp: kim + N distractor gần giống; quét N và bit K.", math="N* = exp(Δ_s²/(2σ_s²(b))).",
  prior="2609.22101 (không lượng tử), poster NeurIPS'26 (thực nghiệm), Block-GTQ, E8 keys.", why="Chẩn đoán D-KTAIL [PRE]: emax tăng theo vị trí.",
  fail="int8 ≈ int4 (poster) ⇒ cơ chế khác (RoPE, sink); hoặc distractor không độc lập.",
  exp="E12.", feas="Trung bình.", cost="khoảng 30 GPU-h (ngữ cảnh dài).", yes="Định luật định lượng đầu tiên bit → độ dài.", no="Phân xử poster: lượng tử không phải nguyên nhân chính.",
  neurips="Cao.", links="B-02, B-06, C-01, C-06", score=(4, 4, 4, 2, 3))

I(id="C-03", name="Bộ lượng tử K thiên lệch (co, clip) tối thiểu rủi ro đuôi", label="[PRE] D-KTAIL + [PM]",
  problem="Quantizer không thiên lệch không tối ưu khi thiệt hại do đuôi.", importance="Cải thiện K 2 bit gần như miễn phí.",
  root="Clip phạm vi giảm bước lượng tử cho phần lớn giá trị, chấp nhận lỗi lớn ở vài outlier.", insight="Chọn hệ số co theo đuôi score (không theo MSE).",
  hyp="H-C3: hệ số co tối ưu phụ thuộc bit: có lợi ở K2 (D-KTAIL: +0,401 so với +0,459) nhưng có hại ở K3 (+0,075 so với +0,052) — đúng như đánh đổi bias–variance: khi phương sai nhỏ, bias chi phối. Cần co thích nghi theo bit.",
  mech="Tìm hệ số clip theo kênh tối thiểu p99.9 của score error trên calibration.", math="min_ρ E[(q·e(ρ))_+^{p}] với p lớn (≈ đuôi).",
  prior="KVQuant, AWQ clip (trọng số), 2605.26266.", why="Đã có tín hiệu.", fail="Chỉ đúng ở 0,6B.", exp="E11.", feas="Cao.", cost="khoảng 6 GPU-h.",
  yes="Thành phần phương pháp.", no="—", neurips="Thấp–trung bình.", links="C-01, C-04", score=(2, 2, 5, 3, 5))

I(id="C-04", name="Lượng tử K theo metric query (GPTQ dọc kênh với H = E[qqᵀ])", label="[PM]",
  problem="Sai số K chỉ quan trọng theo hướng query.", importance="Giảm σ_s trực tiếp ⇒ tăng N*.",
  root="Thiệt hại score = eᵀE[qqᵀ]e.", insight="Bù sai số dọc kênh của mỗi key dùng H query (ước lượng offline).",
  hyp="H-C4: giảm sd và đuôi score ≥ 25% so với per-channel ở K2, ΔNLL giảm.", mech="Như GPTQ, cột = kênh, hàng = token.",
  math="min Σ_t e_tᵀ H_q e_t.", prior="**SQuat 2503.24358** (sai số trực giao với không gian con query) — rất gần.",
  why="—", fail="SQuat đã làm; lợi nhỏ.", exp="D-KTAIL [PRE]: ΔNLL K2 +0,292 so với per-channel +0,459 (−36%); K3 +0,036 so với +0,052 (−31%). Chỉ dùng làm baseline mạnh trong E11/E12.", feas="Cao.", cost="khoảng 4 GPU-h.", yes="Baseline mạnh cho C-01/C-02.", no="—",
  neurips="Thấp (đã có SQuat).", links="C-03", score=(1, 2, 5, 2, 5))

I(id="C-05", name="Sink chung cho trọng số và KV", label="[PM]",
  problem="Sink chi phối cả Fisher của W_k/W_v (D-KTOK) lẫn độ nhạy KV.", importance="Một cơ chế, hai hệ quả.",
  root="Mọi query attend vào sink.", insight="Một bộ sink FP16 (precompute) giải phóng bit cho cả W_k/W_v (A-07) và KV.",
  hyp="H-C5: với sink FP16, K2 per-channel giảm ΔNLL ≥ 30% (theo IntactKV) và tier tái phân bổ được bit k/v.",
  mech="Kết hợp A-07 + IntactKV.", math="—", prior="IntactKV.", why="—", fail="—", exp="E06.", feas="Cao.", cost="gộp trong E06.",
  yes="Câu chuyện thống nhất.", no="—", neurips="Thấp (thành phần).", links="A-07", score=(2, 2, 5, 3, 5))

I(id="C-06", name="Lịch độ chính xác K theo độ dài (log-length precision schedule)", label="[PM]",
  problem="Bit KV cố định bất kể độ dài.", importance="Tối ưu bộ nhớ ngữ cảnh dài.",
  root="Cần σ_s(b) √(2 ln N) < Δ_s ⇒ b tối thiểu tăng theo log log N.", insight="Tăng bit K khi N vượt ngưỡng N*(b).",
  hyp="H-C6: lịch 2→3→4 bit theo N giữ NIAH ≥ 95% với bộ nhớ thấp hơn K4 đồng nhất ≥ 25%.", mech="Từ C-02.",
  math="b*(N) = ½ log₂(2σ_0² ln N / Δ_s²).", prior="Block-GTQ (theo block RoPE), Merrill–Sabharwal (log precision).",
  why="Hệ quả trực tiếp của C-02.", fail="C-02 sai.", exp="E12 (pha 2).", feas="Trung bình.", cost="khoảng 10 GPU-h.", yes="Phương pháp có lý thuyết.", no="—",
  neurips="Trung bình.", links="C-02", score=(3, 3, 3, 1, 4))
