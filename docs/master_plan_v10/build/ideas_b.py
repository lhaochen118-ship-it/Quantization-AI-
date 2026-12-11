from ideas_a import I, IDEAS

I(id="B-01", name="Bộ đếm vượt biên hợp nhất (Margin-Crossing Census, MCC)", label="[HYP] + [PM] (công cụ đo)",
  problem="Mỗi loại lật (token, gate, router, attention) được nghiên cứu riêng; không ai đếm chung và so khả năng dự đoán với proxy bậc hai.",
  importance="Nếu MCC dự đoán thiệt hại lập luận tốt hơn KL/Fisher thì thay đổi cách đánh giá và phân bổ lượng tử.",
  root="Méo hành vi là bậc một theo nhiễu, méo mục tiêu là bậc hai (Mệnh đề II.1).",
  insight="Đếm sự kiện m·m' < 0 tại 4 loại biên trên cùng một tập prompt bằng forward ghép (cùng prefix) FP vs Q.",
  hyp="H-M1: trên ≥ 12 cấu hình (2–4 bit, 3 phương pháp, 2 mô hình), Spearman(MCC, Δacc lập luận) > Spearman(KL trung bình, Δacc) với khoảng cách ≥ 0,2 (bootstrap).",
  mech="Hook ghi biên: logit top-2, score attention top-2 mỗi head, dấu gate SwiGLU, router top-k; trên prefix FP (teacher forcing) ⇒ không bị nhiễu trôi.",
  math="MCC = Σ_types w_type · #{(t,u): sign(m_tu) ≠ sign(m'_tu)}/N; w học bằng hồi quy tuyến tính trên các cấu hình huấn luyện, đánh giá trên cấu hình giữ lại.",
  prior="Flips 2407.09141, DTM 2311.01544, 2608.06564 (shrinkage), 2604.19884 (gate), VSRAQ/EAQuant (router), 2611.12634 (bậc hai). Khác: hợp nhất + so sánh dự đoán + lật attention dưới lượng tử trọng số.",
  why="73–94% fork đầu tiên rơi vào top-20% entropy [PRE]; vách đá 2 bit [VSF].",
  fail="KL đã đủ (proxy bậc hai giải thích hết); hoặc các loại lật tương quan hoàn toàn với nhau ⇒ không có thông tin mới.",
  exp="E08.", feas="Cao (chỉ forward).", cost="khoảng 20 GPU-h.",
  yes="Đóng góp khám phá chính của bài thứ hai; một thước đo mới cho cộng đồng.", no="Xác nhận proxy bậc hai đủ cho dự đoán ⇒ củng cố bài tier.",
  neurips="Cao nếu đúng (lý thuyết + thước đo).", links="B-02, B-03, B-06, A-10", score=(4, 5, 4, 3, 4))

I(id="B-02", name="Định luật vách đá: ln P_flip ∝ −4^b ở vị trí cam kết", label="[MATH] + [HYP]",
  problem="Vì sao 3 bit suy giảm còn 2 bit sụp? Chưa có lời giải thích định lượng.",
  importance="Dự đoán được bit tối thiểu an toàn cho từng mô hình/tác vụ trước khi chạy.",
  root="Nhiễu ∝ 2^{-b}, biên ở vị trí cam kết lớn nhưng hữu hạn; xác suất lật là Φ(−m/σ).",
  insight="Đo mật độ biên p_m(·) và thang nhiễu σ(b) (ở 4 bit, rẻ) ⇒ ngoại suy P_flip ở 3, 2 bit.",
  hyp="H-M2a: hồi quy log(−ln P_flip) theo b cho độ dốc ≈ ln 4 (khoảng tin cậy chứa 1,39) trên các vị trí biên lớn; H-M2b: dự đoán từ 4 bit sai < 2× ở 3 bit.",
  mech="RTN/GPTQ ở b ∈ {2; 2,5; 3; 3,5; 4; 5} (bit phân số qua tier); đo σ(b) = sd(z' − c z) theo vị trí.",
  math="§II.5.1: P = Φ(−(c m + β)/σ); σ = σ_0 2^{-b}.", prior="2608.06564 (c(b)), 2604.19884 (hai chế độ) — không có luật 4^b.",
  why="Mô hình đơn giản, dự đoán sắc, dễ bác bỏ.", fail="σ không theo 2^{-b} (lan truyền phi tuyến, c(b) sụp trước) ⇒ luật dạng khác.",
  exp="E09.", feas="Cao.", cost="khoảng 10 GPU-h.", yes="Một 'định luật' kiểu scaling-law cho lượng tử.", no="Bác bỏ mô hình Gauss ⇒ đo đuôi thực.",
  neurips="Cao (nếu khớp trên nhiều họ).", links="B-01, B-03, C-02", score=(4, 4, 5, 2, 5))

I(id="B-03", name="Luật độ dài N*(b) cho chuỗi lập luận", label="[HYP]",
  problem="Lượng tử hại lập luận dài nhiều hơn ngắn (2504.04823); chưa có luật định lượng.",
  importance="Cho phép chọn bit theo độ dài lập luận dự kiến (TTS, agent).",
  root="Xác suất thành công ≈ exp(−N ρ(b)).", insight="Dùng các bài toán có độ dài điều khiển được (số bước số học tổng hợp, GSM8K theo số bước) để đo ρ(b).",
  hyp="H-M3: −ln(acc_Q/acc_FP) tuyến tính theo N (R² ≥ 0,8) ở mỗi b; ρ(b) giảm theo 4^b (ln ρ tuyến tính theo 4^b hoặc theo b — so mô hình).",
  mech="Tác vụ tổng hợp k-bước (cộng dồn, truy vết biến) với k = 2..64 + GSM8K chia theo số bước tham chiếu.",
  math="P_succ(N,b) ≈ exp(−N ρ(b)), N* = 1/ρ.", prior="2504.04823 (thực nghiệm), 2606.00206. Chưa có luật.",
  why="Dữ liệu FORQ V10 đã cho thấy cắt cụt khi chuỗi dài.", fail="Lỗi không độc lập theo bước (tự sửa sai, 'wait') ⇒ không theo hàm mũ.",
  exp="E10.", feas="Cao.", cost="khoảng 25 GPU-h.", yes="Kết quả trung tâm cho bài khám phá.", no="Ghi nhận cơ chế tự sửa — vẫn là phát hiện.",
  neurips="Cao.", links="B-02, C-02, D-03", score=(3, 5, 4, 2, 4))

I(id="B-04", name="Phân bổ nhận biết biên (Margin-Aware Tier)", label="[PM]",
  problem="Mục tiêu tier là bậc hai (½ f E); ở 2 bit thiệt hại do vượt biên.",
  importance="Có thể cứu chế độ 2 bit hoặc dịch vách đá.", root="Hàm thiệt hại thực là Φ(−m/σ(b)), không phải σ².",
  insight="Thay f_r bằng 'rủi ro vượt biên' r_r(b) = E_t[φ(m_t/σ_t) · |∂m_t/∂y_r|] — trọng số phụ thuộc bit.",
  hyp="H-M4: ở W2g64/W2.5, MA-Tier giảm tỉ lệ fork ≥ 20% và tăng độ chính xác GSM8K so với tier ở cùng byte; ở W3 không kém.",
  mech="Ước lượng σ_t(b) từ D–R + Jacobian; trọng số hàng mới; Lagrangian lặp (vì σ phụ thuộc phân bổ).",
  math="min Σ_t Φ(−m_t/σ_t({b_r})) với σ_t² ≈ Σ_r (∂m_t/∂y_r)² E_r(b_r) ⇒ gradient theo E_r có trọng số φ(m_t/σ_t)·(∂m_t/∂y_r)².",
  prior="FORQ (bậc hai), OnPTQ/FAIR-Calib (calibration theo quyết định). Chưa có phân bổ bit theo rủi ro vượt biên.",
  why="Nếu B-01/B-02 đúng thì đây là hệ quả phương pháp tự nhiên.", fail="Ước lượng σ_t kém; trọng số dồn vào vài token (như QWER bản đầu thất bại).",
  exp="E14 (sau E08/E09).", feas="Trung bình.", cost="khoảng 30 GPU-h.", yes="Phương pháp từ lý thuyết — 'Hybrid' hoàn chỉnh.", no="Giữ phần lý thuyết là khám phá.",
  neurips="Cao nếu thắng.", links="B-01, B-02, A-10", score=(4, 4, 3, 1, 3))

I(id="B-05", name="Bảo vệ token cam kết (dừng, định dạng, đáp án)", label="[HYP]",
  problem="Calibration C4 làm 54% câu trả lời bị cắt (không dừng đúng).", importance="Lỗi định dạng/dừng là lỗi rẻ nhất để sửa.",
  root="Biên của token dừng/định dạng có thể nhỏ và miền C4 không có chúng.", insight="Đo biên riêng tại token cam kết; bảo vệ bằng calibration có cấu trúc trả lời hoặc bằng hàng của lm_head liên quan.",
  hyp="H-M5: tỉ lệ lật tại token dừng/định dạng cao hơn ≥ 3× so với token thường ở cùng biên trung bình.",
  mech="Gắn nhãn token cam kết (EOS, '\\boxed', '####', số cuối); MCC theo loại.", math="—",
  prior="ReQAT (token entropy thấp), 2606.00206.", why="Dữ liệu V10 sẵn có.", fail="Lật ở token cam kết chỉ là hệ quả của lật trước đó.",
  exp="E08 (phân tích phụ).", feas="Cao.", cost="khoảng 3 GPU-h.", yes="Mục cơ chế mạnh.", no="—", neurips="Trung bình.",
  links="B-01, A-10", score=(3, 3, 5, 3, 5))

I(id="B-06", name="Lật pattern attention dưới lượng tử trọng số", label="[HYP]",
  problem="Chưa có bài cô lập lật argmax attention do lượng tử *trọng số* (agent).",
  importance="Có thể là cơ chế ẩn của lỗi truy xuất trong ngữ cảnh dài khi chỉ lượng tử trọng số.",
  root="Sai số q_proj/k_proj làm đổi score; head truy xuất có biên score nhỏ khi nhiều distractor.",
  insight="Đo top-1 key của head truy xuất (induction/retrieval heads) FP vs Q.", hyp="H-M6: tỉ lệ lật attention ở head truy xuất tăng theo ln N và dự đoán lỗi NIAH tốt hơn ΔPPL.",
  mech="Xác định head truy xuất (như retrieval-head detection); đo top-1 lật; tương quan với lỗi NIAH.",
  math="§II.5.3 với σ_s do lượng tử W_q, W_k.", prior="Retrieval heads (Wu et al. 2024, cần đối chiếu mã); 2609.22101.",
  why="Kết nối B và C.", fail="Lật attention hiếm, lỗi chủ yếu do MLP.", exp="E12 (phân tích phụ).", feas="Trung bình.", cost="khoảng 8 GPU-h.",
  yes="Phát hiện mới cụ thể.", no="—", neurips="Trung bình–cao.", links="B-01, C-02", score=(4, 3, 4, 1, 4))

I(id="B-07", name="Ước lượng c(b) và σ(b) như bộ dự báo rẻ trước triển khai", label="[PM]",
  problem="Đánh giá lập luận dài tốn kém; cần dự báo rẻ.", importance="Công cụ thực dụng.",
  root="c, σ đo được từ logit trên vài nghìn token teacher-forced.", insight="Kết hợp (c, σ, p_m) ⇒ dự đoán Δacc và N*.",
  hyp="H-M7: dự báo từ 4k token sai số tuyệt đối < 3 điểm trên GSM8K cho ≥ 70% cấu hình.", mech="Hồi quy đơn giản, kiểm tra chéo giữa mô hình.",
  math="Δacc ≈ 1 − exp(−N Σ_t h_t Φ(−(c m_t+β)/σ)).", prior="2608.06564 (AUC theo biên).", why="—", fail="Phụ thuộc tác vụ mạnh.",
  exp="E10 (phân tích).", feas="Cao.", cost="CPU.", yes="Công cụ phát hành.", no="—", neurips="Trung bình.", links="B-02, B-03", score=(3, 3, 5, 1, 5))
