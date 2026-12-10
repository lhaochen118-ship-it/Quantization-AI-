from ideas_a import I, IDEAS

I(id="D-01", name="Trần test-time scaling do bias làm tròn tất định; dither theo mẫu", label="[SPEC] (phần lớn NOVEL)",
  problem="Majority vote/best-of-N với mô hình lượng tử có thể bão hoà thấp hơn vì mọi mẫu chia sẻ cùng một sai số làm tròn.",
  importance="TTS là cách chính để tăng chất lượng lập luận khi triển khai; nếu lượng tử đặt trần thì cần biết.",
  root="Lỗi tương quan giữa mẫu: thành phần bias chung không bị trung bình hoá bởi bỏ phiếu.",
  insight="Làm tròn ngẫu nhiên có hạt giống khác nhau cho mỗi mẫu (hoặc K bản sao) biến bias chung thành nhiễu độc lập.",
  hyp="H-T1: acc_maj@N của bản lượng tử bão hoà thấp hơn FP16 với khoảng cách không giảm khi N ≥ 16; dither K = 4 bản giảm khoảng cách ≥ 30% ở N = 64.",
  mech="K bản lượng tử với seed làm tròn ngẫu nhiên khác nhau (cùng byte mỗi bản), luân phiên theo mẫu.",
  math="Với p_i = p̄ + bias + ε_i: acc_maj(N→∞) = 1[p̄ + bias > ½] ⇒ trần; dither: bias_k ~ i.i.d. ⇒ trung bình bias → 0.",
  prior="Ex Uno Pluria (phân loại), mixed-precision voting. Chưa có cho TTS lập luận.", why="Lý thuyết đơn giản, kiểm rẻ.",
  fail="Bias chung nhỏ so với phương sai lấy mẫu; dither làm giảm acc mỗi mẫu nhiều hơn lợi đa dạng.",
  exp="E18.", feas="Trung bình (bộ nhớ K bản: dùng mô hình nhỏ hoặc requantize on-the-fly).", cost="khoảng 30 GPU-h.",
  yes="Phát hiện mới, dễ kể chuyện.", no="Xác nhận TTS bù được lượng tử — cũng hữu ích.", neurips="Trung bình–cao.", links="B-03, D-02", score=(5, 4, 3, 1, 3))

I(id="D-02", name="Tương quan lỗi giữa các mẫu của mô hình lượng tử", label="[HYP]",
  problem="Chưa đo tương quan lỗi theo câu hỏi giữa FP và Q.", importance="Điều kiện cần cho D-01.",
  root="—", insight="So phân phối p_i (xác suất đúng mỗi câu) FP vs Q.", hyp="H-T2: phần lớn mất mát của Q nằm ở các câu có p_i giảm đồng loạt (bias) chứ không ở phương sai.",
  mech="64 mẫu/câu, GSM8K/MATH-500.", math="Phân rã Δacc = E[Δp_i] và phân phối Δp_i.", prior="2502.11027.",
  why="—", fail="—", exp="E18 (pha 1).", feas="Cao.", cost="khoảng 10 GPU-h.", yes="Mở đường D-01.", no="Hạ D-01.", neurips="Thấp (thành phần).",
  links="D-01", score=(3, 3, 5, 1, 4))

I(id="D-03", name="Agent dài hạn: vượt biên ở token gọi công cụ và tích luỹ lỗi", label="[SPEC]",
  problem="Agent nhiều bước nhạy với lỗi định dạng gọi công cụ.", importance="Triển khai agent trên thiết bị.",
  root="Mỗi lần gọi công cụ là một vị trí cam kết.", insight="Áp dụng B-03 cho số bước agent.",
  hyp="H-T3: tỉ lệ thành công tác vụ agent giảm theo exp(−N_tool ρ(b)).", mech="Benchmark agent nhỏ (tool-use tổng hợp).",
  math="Như B-03.", prior="Ít.", why="—", fail="Benchmark agent nhiễu lớn.", exp="Hoãn (sau E10).", feas="Thấp–trung bình.", cost="khoảng 20 GPU-h.",
  yes="Mở rộng sang agent.", no="—", neurips="Trung bình.", links="B-03", score=(3, 3, 2, 1, 3))

I(id="D-04", name="Lạm phát token như hiện tượng biên", label="[HYP]",
  problem="Mô hình lượng tử suy nghĩ dài hơn (2606.25519, 2606.00206).", importance="Chi phí suy luận ẩn.",
  root="Biên giữa 'kết luận' và 'wait' nhỏ ⇒ lật sang 'wait' thường xuyên.", insight="Đo biên tại vị trí kết luận.",
  hyp="H-T4: tỉ lệ lật 'kết luận→wait' giải thích ≥ 50% lạm phát độ dài.", mech="MCC tại token kết luận.",
  math="—", prior="2606.25519, 2606.00206.", why="—", fail="—", exp="E08 (phân tích phụ).", feas="Cao.", cost="gộp.",
  yes="Giải thích cơ chế cho hiện tượng đã biết.", no="—", neurips="Thấp–trung bình.", links="B-01, B-05", score=(3, 2, 4, 1, 5))

I(id="E-01", name="Độ bền của delta RL dưới lượng tử (thu hẹp)", label="[HYP]; cơ chế đã bị scoop",
  problem="Thiếu đo hệ thống tỉ lệ delta RL vs SFT sống sót ở INT3/4/NVFP4 và hồi quy hành vi về base.",
  importance="Nhiều mô hình phát hành là RL trên base; lượng tử có thể xoá phần RL.",
  root="|δ| ≪ Δ (bước lượng tử) ⇒ Q(w+δ) ≈ Q(w).", insight="Đo SNR từng trọng số |δ|/Δ và SNR chức năng √(nδ/Δ); đo KL(Q(W_rl)‖W_base) vs KL(Q(W_rl)‖W_rl).",
  hyp="H-E1: ở W3, ≥ 50% lợi RL trên MATH-500 mất, nhiều hơn lợi SFT ở cùng bit.",
  mech="Cặp công khai: Qwen3-0.6B-Base vs Qwen3-0.6B; DeepSeek-R1-Distill-Qwen-1.5B vs DeepScaleR-1.5B-Preview.",
  math="E[Q(w+δ) − Q(w)] = δ dưới dither; SNR = |δ|/Δ.", prior="DAQ, 2611.32064, QuRL, Path Not Taken, QuantLRM, CAQ.",
  why="—", fail="RL delta không nhỏ hơn SFT delta.", exp="E21 (thấp ưu tiên).", feas="Cao.", cost="khoảng 15 GPU-h.",
  yes="Mục phụ có giá trị.", no="—", neurips="Thấp–trung bình (đông).", links="E-02", score=(2, 3, 4, 1, 4))

I(id="E-02", name="Tier trung thành delta (bit theo SNR delta)", label="[PM]",
  problem="Phân bổ theo Fisher bỏ qua nơi RL thay đổi.", importance="Giữ lợi hậu huấn luyện.",
  root="—", insight="Thêm số hạng λ‖Q(W)−W − (Q(W_base)−W_base)‖ hoặc trọng số hàng theo ‖δ_r‖/Δ_r.",
  hyp="H-E2: tier-delta giữ ≥ 2 điểm MATH-500 hơn tier ở W3.", mech="—", math="—", prior="DAQ, QuantLRM.",
  why="—", fail="—", exp="Chỉ nếu E21 dương.", feas="Trung bình.", cost="khoảng 15 GPU-h.", yes="—", no="—", neurips="Thấp.",
  links="E-01", score=(2, 2, 3, 1, 3))

I(id="F-01", name="Kernel GEMM tier cho M ≥ 8 (tensor core)", label="[PM]",
  problem="Tier chậm hơn uniform 6–18% ở M ≥ 8; chỉ ngang ở M = 1.", importance="Claim triển khai thực.",
  root="Kernel hiện tại là GEMV-style; bit trộn theo hàng phá cấu trúc tile.", insight="Hoán vị hàng thành khối đồng nhất bit (đã làm cho mặt 2 bit), dùng MMA FP16 sau giải lượng tử theo khối.",
  hyp="H-SP: tier ≤ 1,05× uniform ở M ∈ {8, 32} trên RTX và L4, E2E.", mech="Triton/CUTLASS; tile theo tier.",
  math="—", prior="Marlin, QServe, BitBLAS.", why="Mặt 2 bit giữ thứ tự hàng đã gỡ 11% thời gian.", fail="Phụ phí hoán vị đầu ra.",
  exp="E15.", feas="Trung bình.", cost="khoảng 15 GPU-h + công sức.", yes="Claim tốc độ sạch.", no="Rút claim tốc độ ở batch.",
  neurips="Bắt buộc cho phần hệ thống.", links="A-06", score=(1, 3, 3, 2, 3))

I(id="F-02", name="W4A4 mix NVFP4/MXFP6/MXFP8 theo output-Fisher", label="[PM]",
  problem="W4A4 NVFP4 có sai số lớn; mix định dạng chưa tối ưu theo Fisher.", importance="Tốc độ prefill trên Blackwell.",
  root="—", insight="Như A-06 nhưng cả activation.", hyp="Gộp với A-06.", mech="—", math="—", prior="MicroMix.", why="—", fail="—",
  exp="E16.", feas="Thấp–trung bình.", cost="gộp.", yes="—", no="—", neurips="Trung bình.", links="A-06", score=(2, 3, 2, 1, 2))

I(id="F-03", name="Chuẩn sổ byte trung thực (benchmark)", label="[PM] (đóng góp cộng đồng)",
  problem="Nhiều bài so 'bit' bỏ qua metadata (scale, zero, chỉ số, bảng mã).", importance="So sánh công bằng.",
  root="—", insight="Công bố công cụ đếm byte thật cho mọi phương pháp, và bảng lại các số 2 bit đã công bố dưới sổ byte này.",
  hyp="—", mech="Script đọc checkpoint thực.", math="—", prior="—", why="Dự án đã có sổ byte.", fail="—", exp="Gộp trong E20.",
  feas="Cao.", cost="CPU.", yes="Tăng độ tin cậy.", no="—", neurips="Thấp (phụ lục).", links="A-05", score=(2, 2, 5, 3, 5))

I(id="G-01", name="Lý thuyết điều khiển: bù sai số tại lớp có độ lợi cao nhất", label="[SPEC]",
  problem="Bù sai số (LoRA, low-rank) được đặt đều.", importance="Ngân sách bù nhỏ.",
  root="Độ lợi Jacobian theo độ sâu không đều (block cuối 4×).", insight="Coi nhiễu lượng tử là nhiễu loạn; đặt bộ bù hạng thấp ở nơi chuẩn H∞ của J_{ℓ→L} lớn.",
  hyp="H-G2: đặt bù hạng r tại 10% lớp có độ lợi cao nhất cho ΔNLL tốt hơn đặt đều cùng tham số.", mech="Ước lượng độ lợi bằng CNRG.",
  math="—", prior="QLoRA-style compensators, CNRG.", why="—", fail="—", exp="Hoãn.", feas="Trung bình.", cost="khoảng 15 GPU-h.", yes="—", no="—",
  neurips="Thấp–trung bình.", links="A-05", score=(3, 2, 3, 1, 3))

I(id="G-02", name="RMT: dự đoán lợi của tier từ phổ (không cần dữ liệu)", label="[SPEC]",
  problem="Muốn biết trước mô hình nào lợi nhiều.", importance="Chọn mô hình/bit.",
  root="sd log f phụ thuộc phổ đuôi nặng của trọng số.", insight="Dùng chỉ số đuôi (HT-SR) dự đoán sd log f và Γ.",
  hyp="H-G3: tương quan hạng giữa chỉ số đuôi phổ và lợi tier ≥ 0,5 trên 20 (mô hình × bit).", mech="—", math="—", prior="WeightWatcher.",
  why="—", fail="—", exp="Phân tích trên dữ liệu V10–V14 (CPU).", feas="Cao.", cost="CPU.", yes="—", no="—", neurips="Thấp.", links="A-01", score=(3, 2, 5, 1, 5))

I(id="G-03", name="Bảo vệ lỗi không đồng đều (UEP) — khung mã hoá kênh", label="[SPEC]",
  problem="Thiếu ngôn ngữ thống nhất cho 'cấp bit theo tầm quan trọng'.", importance="Định khung lý thuyết.",
  root="—", insight="Lượng tử = kênh có rate; quyết định = ký hiệu cần bảo vệ; tier + biên = UEP.",
  hyp="—", mech="—", math="—", prior="UEP cổ điển.", why="—", fail="—", exp="Viết (không thí nghiệm).", feas="Cao.", cost="0.", yes="—", no="—",
  neurips="Thấp.", links="B-04", score=(2, 1, 5, 1, 5))

I(id="G-04", name="Rate–distortion tác vụ ở rate thấp với bảng chữ cái hữu hạn", label="[MATH]",
  problem="Lý thuyết rate thấp còn mở (Polyanskiy).", importance="Phần lý thuyết bài chính.",
  root="—", insight="Với 𝓑 hữu hạn, bài toán phân bổ là knapsack nhiều lựa chọn; cận đối ngẫu chặt (T2) và khoảng trống Γ.",
  hyp="—", mech="—", math="Lagrangian đối ngẫu; tính lồi của bao D–R.", prior="Waterfilling, BAQ.", why="T2 đã đo.",
  fail="—", exp="E03.", feas="Cao.", cost="CPU.", yes="Mục lý thuyết.", no="—", neurips="Trung bình (thành phần).", links="A-02", score=(3, 2, 5, 3, 5))

I(id="H-01", name="MoE: tier theo expert × biên router", label="[PM]",
  problem="Lượng tử MoE làm lật route (khoảng 31% thiệt hại qua route, 2608.11212).", importance="MoE là kiến trúc chủ đạo.",
  root="Router có biên nhỏ.", insight="Phân bổ bit theo (tần suất route × output-Fisher), giữ router FP16, đo route flip.",
  hyp="H-H1: tier trên Qwen3-30B-A3B ở W3 thắng GPTQ cùng byte và giảm route flip.", mech="Offload engine như 70B.",
  math="—", prior="VSRAQ, EAQuant, EAC-MoE.", why="—", fail="Bộ nhớ/chi phí.", exp="E22 (mở rộng).", feas="Trung bình.", cost="khoảng 30 GPU-h.",
  yes="Tổng quát hoá kiến trúc.", no="—", neurips="Trung bình.", links="B-01, A-01", score=(2, 4, 3, 1, 2))

I(id="H-02", name="VLM: Fisher theo modality", label="[SPEC]", problem="Token thị giác và văn bản nhạy khác nhau.", importance="VLM triển khai.",
  root="—", insight="Fisher tính riêng cho token ảnh và chữ.", hyp="—", mech="—", math="—", prior="OnPTQ (MLLM).", why="—", fail="—",
  exp="Hoãn.", feas="Thấp.", cost="—", yes="—", no="—", neurips="Thấp.", links="A-10", score=(2, 2, 2, 1, 2))

I(id="H-03", name="Diffusion: độ nhạy theo bước thời gian", label="[SPEC]", problem="—", importance="—", root="—", insight="Fisher phụ thuộc t.",
  hyp="—", mech="—", math="—", prior="Q-Diffusion và hậu duệ.", why="—", fail="—", exp="Ngoài phạm vi.", feas="Thấp.", cost="—", yes="—", no="—",
  neurips="Thấp.", links="—", score=(1, 2, 2, 1, 2))
