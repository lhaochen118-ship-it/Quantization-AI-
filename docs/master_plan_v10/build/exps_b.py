from exps_a import E, EXPS, STAT_PPL, STAT_ACC

E(id="E08", phase="G-C", prio="P1", gpuh=20, ig="Rất cao (bài khám phá)",
  q="Các sự kiện vượt biên (logit, attention, gate, router, cam kết) có dự đoán thiệt hại lập luận tốt hơn KL/Fisher không?",
  hyp="H-M1 (B-01) + H-M5 (B-05) + H-T4 (D-04).", motiv="Lý thuyết hai chế độ §II.5; 2608.06564 đã có phần token.",
  pred="MCC ρ ≈ 0,8; KL ρ ≈ 0,5 với Δacc; lật ở token cam kết cao gấp 3×.",
  model="Qwen3-4B, Llama-3-8B-Instruct (meta-llama/Meta-Llama-3-8B-Instruct); MoE phụ: Qwen3-30B-A3B nếu E22 chạy", data="GSM8K test 500 câu (tập con cố định, hash), MATH-500 200 câu",
  qcfg="12 cấu hình: {RTN, GPTQ, tier} × {W2g64, W3g128, W4g128} × 2 mô hình − (RTN W2 sụp, thay bằng W2,5 tier)", base="FP16", vars="Cấu hình",
  hparams="Teacher forcing trên trace FP16 greedy; ghép Gumbel cho free-running (seed 0..3)", metrics="π_τ, c_τ, σ_τ, p_τ(0), KL, TV, first-fork, Δacc", seeds="4 seed lấy mẫu",
  proc="1) Viết `qlab/probes/mcc.py` (hook ghi top-2 logit, top-1 key + biên mỗi head, dấu gate, router top-k); 2) protocol V15-P4 khoá trọng số MCC = hồi quy trên 8 cấu hình, đánh giá 4 cấu hình giữ lại (cố định trước); 3) chạy; 4) leave-one-config-out.",
  res="Forward-only; khoảng 20 GPU-h (lưu trace nén)", crit="Thành công: H-M1 (khoảng cách ρ ≥ 0,2, KTC bootstrap loại 0). Thất bại: KL ≥ MCC ⇒ báo cáo 'proxy bậc hai đủ cho dự đoán' (củng cố bài chính), hạ B-04.",
  anal="Spearman với KTC bootstrap theo cấu hình (n = 12, nhỏ ⇒ thêm Kendall và leave-one-out); hồi quy logistic theo vị trí.", follow="Đạt → E09, E10, E14. Gate flip chi phối ⇒ kết nối 2604.19884.",
  art="`results/v15-e08-*` (trace nén, ≤ 50 MB/cấu hình, ngoài repo nếu lớn)", dep="E00; E07 (dùng lại trace FP16)")

E(id="E09", phase="G-C", prio="P1", gpuh=12, ig="Cao / rẻ",
  q="Xác suất lật ở vị trí cam kết có theo luật vách đá ln P ∝ −4^b không? Thứ hạng tier/uniform có đảo giữa KL và lật ở 2 bit (Bổ đề V.5) không?",
  hyp="H-M2a, H-M2b (B-02); H-M2c: ở W3 tier tốt hơn uniform theo cả KL và lật; ở W2 tier tốt hơn theo KL nhưng khoảng cách theo lật thu hẹp ≥ 50%.",
  motiv="Lời giải thích định lượng cho vách đá 2 bit.", pred="Độ dốc gần ln 4 trên vị trí biên lớn; c(b) giảm nhanh dưới 3 bit.",
  model="Qwen3-1.7B, Qwen3-4B, Llama-3-8B", data="Trace FP16 của E07/E08 (teacher forcing)", qcfg="b ∈ {2; 2,5; 3; 3,5; 4; 5; 6} uniform qua random-tier (bit phân số), RTN và GPTQ",
  base="FP16", vars="b, phương pháp", hparams="Nhóm 128", metrics="P_flip theo bin biên; c(b), σ(b); độ dốc hồi quy", seeds="0,1",
  proc="1) Lượng tử từng b; 2) teacher-forced forward; 3) fit m' = c m + β + σ ξ theo bin; 4) kiểm định độ dốc.", res="khoảng 12 GPU-h",
  crit="Thành công: KTC độ dốc chứa ln 4 ở ≥ 2/3 mô hình và dự báo 3 bit từ 4 bit sai < 2×. Thất bại: luật khác (báo cáo dạng thực nghiệm).",
  anal="Hồi quy có trọng số; bootstrap theo câu.", follow="Đạt → mục lý thuyết trung tâm bài khám phá; E14.", art="`results/v15-e09-*`", dep="E08")

E(id="E10", phase="G-C", prio="P2", gpuh=25, ig="Cao",
  q="Độ chính xác giảm theo exp(−N ρ(b)) theo độ dài chuỗi lập luận không?", hyp="H-M3 (B-03), H-M7 (B-07).",
  motiv="Luật N* cho chọn bit theo độ dài.", pred="Tuyến tính trong log với R² ≥ 0,8; ρ(b) giảm mạnh theo b.",
  model="Qwen3-4B, Llama-3-8B-Instruct", data="Tác vụ tổng hợp (truy vết biến k bước, cộng dồn k bước; sinh bằng script có seed 101/202/303 cho train/dev/final) + GSM8K chia theo số bước tham chiếu",
  qcfg="W3g128, W4g128, W2,5 (tier); GPTQ và tier", base="FP16", vars="k ∈ {2,4,8,16,32,64}, b", hparams="Greedy; max_new theo k",
  metrics="acc(k, b); ρ(b); N*", seeds="3 seed dữ liệu", proc="1) `qlab/tasks/synth_chain.py`; 2) chạy lưới; 3) fit.", res="khoảng 25 GPU-h",
  crit="Thành công: H-M3 ở cả hai mô hình. Thất bại: đường cong phẳng rồi gãy (tự sửa sai) ⇒ báo cáo cơ chế tự sửa.",
  anal="Hồi quy phi tuyến, bootstrap theo bài.", follow="Đạt → hình 'N*(b)' trung tâm.", art="`results/v15-e10-*`, bộ tác vụ tổng hợp (có seed)", dep="E08")

E(id="E11", phase="G-C", prio="P2", gpuh=12, ig="Trung bình–cao / rẻ",
  q="Thước đo nào (MSE, đuôi score, TV/KL attention) dự đoán đúng thứ hạng ΔNLL giữa các KV quantizer?",
  hyp="H-C1 (đã chỉnh) và H-C3 (co thích nghi theo bit).", motiv="D-KTAIL: đuôi dự đoán sai cho quantizer thiên lệch ở K3.",
  pred="TV/KL ρ ≥ 0,9; MSE ρ ≈ 0,6; đuôi đúng trong họ không thiên lệch.", model="Qwen3-1.7B-Base, Llama-3-8B, Qwen2.5-3B",
  data="WikiText-2 test 2048 (8 cửa sổ), C4-val", qcfg="K-only và V-only, 2/3 bit; 10 quantizer: tok, chan (KIVI), chan-clip{0,8;0,9}, chanqm, Hadamard+tok, sd, sdc, TurboQuant-lite (rotation + scalar), V-noise-shaping α ∈ {0,5; 1} (từ V10-PROPOSAL)",
  base="FP16", vars="Quantizer", hparams="Block 128 (KIVI), V block B ∈ {32,128}", metrics="ΔNLL, MSE, p99.9 score error, TV/KL attention (theo bin vị trí)", seeds="0",
  proc="1) Port `ktail.py` thành job `kv2`; 2) chạy; 3) tương quan hạng.", res="khoảng 12 GPU-h", crit="Thành công: TV/KL vượt MSE với khoảng cách ρ ≥ 0,2. Thất bại: MSE đủ ⇒ C-01 bị bác.",
  anal="Spearman/Kendall, bootstrap theo quantizer.", follow="Đạt → thước đo cho E12.", art="`results/v15-e11-*`", dep="E00")

E(id="E12", phase="G-C", prio="P2", gpuh=30, ig="Cao",
  q="ln N*_attn có tăng ≈ 4× mỗi bit K (Gauss) và chậm hơn với quantizer đuôi nặng không? Lật attention dưới lượng tử trọng số có dự đoán lỗi truy xuất không?",
  hyp="H-C2 (C-02), H-M6 (B-06), H-C6 (C-06, pha 2).", motiv="Luật bit → độ dài; phân xử poster 'int8 ≈ int4'.",
  pred="N*(K2) khoảng 10³–10⁴; N*(K3) ≫ 10⁴ (vượt ngữ cảnh) ⇒ cần đo ở K2 và K2,5.",
  model="meta-llama/Llama-3.1-8B-Instruct (128k), Qwen/Qwen3-8B", data="NIAH tổng hợp: kim + N distractor gần giống, N ∈ {2⁴..2¹⁴}; RULER (seed 101/202/303) làm kiểm tra ngoài",
  qcfg="K ∈ {2; 2,5; 3; 4; 8} với chan, chanqm, sd (đuôi nặng); V4; trọng số FP16 (pha 1), W3 tier/GPTQ (pha 2: lật attention)", base="FP16, KIVI-2, KVQuant (nếu cài được), Block-GTQ (nếu code có)", vars="N, b_K, quantizer",
  hparams="Ngữ cảnh ≤ 32k", metrics="acc(N), N* tại 50%, max score error, tỉ lệ lật top-1 ở head truy xuất", seeds="3 seed dữ liệu",
  proc="1) `qlab/tasks/niah_distract.py`; 2) quét; 3) fit ln N* theo b và 4^b.", res="Ngữ cảnh dài: RTX 96 GB; khoảng 30 GPU-h",
  crit="Thành công: mô hình 4^b tốt hơn mô hình tuyến tính theo b (AIC) ở cả hai mô hình, và sd có N* nhỏ hơn đa thức. Thất bại: N* không phụ thuộc b (đồng ý poster) ⇒ báo cáo cơ chế khác.",
  anal="Hồi quy logistic acc theo (ln N, b); bootstrap.", follow="Đạt → bài KV (dự phòng 1).", art="`results/v15-e12-*`", dep="E11")

E(id="E13", phase="G-D", prio="P3", gpuh=12, ig="Trung bình", q="Tier trong cơ sở riêng của G (v→o, residual) có sửa cross-row và cải thiện ΔNLL không?",
  hyp="H-G1 (A-03).", motiv="T1 cross-row 0,32.", pred="Cross-row < 0,1; ΔNLL −0,01 đến −0,03.", model="Llama-3-8B", data="WikiText-2, C4-val", qcfg="W3g128",
  base="tier, tier + Hadamard R1", vars="Cơ sở (chuẩn, G-eigen, Hadamard)", hparams="—", metrics="ΔNLL, cross-row T1", seeds="0,1,2",
  proc="Cài phép quay hấp thụ; chạy tier.", res="khoảng 12 GPU-h", crit="Thành công: ΔNLL < −0,01 có ý nghĩa. Thất bại: bỏ.", anal=STAT_PPL, follow="—", art="`results/v15-e13-*`", dep="E05")

E(id="E14", phase="G-D", prio="P3", gpuh=30, ig="Cao nếu E08/E09 đạt", q="MA-Tier có giảm fork và tăng độ chính xác ở 2,5–3 bit so với tier cùng byte không?",
  hyp="H-M4 (B-04).", motiv="Hệ quả phương pháp của lý thuyết biên.", pred="Fork −20%, acc +2 điểm ở W2,5; W3 không kém.", model="Qwen3-4B, Llama-3-8B-Instruct",
  data="GSM8K, MATH-500; calib trace tự sinh", qcfg="W2,5 (tier), W3g128", base="tier, GPTQ", vars="λ trộn ∈ {0; 0,25; 0,5; 1}", hparams="K vị trí rủi ro = 4096",
  metrics="Acc, first-fork, MCC", seeds="0,1,2", proc="1) Cài `alloc_mode=margin`; 2) chọn λ trên dev; 3) final.", res="khoảng 30 GPU-h",
  crit="Thành công: H-M4. Thất bại: lý thuyết vẫn đứng như khám phá, không có phương pháp.", anal=STAT_ACC, follow="Đạt → 'Hybrid' trọn vẹn.", art="`results/v15-e14-*`", dep="E08, E09, E07")

E(id="E15", phase="G-D", prio="P2", gpuh=15, ig="Trung bình (bắt buộc cho claim tốc độ)", q="Kernel tier có đạt ≤ 1,05× uniform ở M ∈ {8, 32} và E2E không?",
  hyp="H-SP (F-01).", motiv="N5.", pred="Tier cột đạt; tier hàng khó.", model="Llama-3-8B, Llama-2-13B (các lớp)", data="—", qcfg="W3g128, W2g64 (và {3..6} nếu E03 đạt)",
  base="uniform cùng kernel; Marlin (W4) làm mốc", vars="M ∈ {1,8,32,128}, GPU (RTX PRO 6000, L4)", hparams="Autotune theo lớp (khoá cấu hình như N10)",
  metrics="Thời gian lớp, tokens/s E2E, băng thông đạt được, p50/p95", seeds="—", proc="1) Mở rộng `speed.py`; 2) 50 warmup / 200 lần đo; 3) E2E decode 512 token.",
  res="khoảng 15 GPU-h", crit="Thành công: H-SP. Thất bại: chỉ claim M = 1, nói rõ.", anal="Trung vị và KTC bootstrap thời gian.", follow="—", art="`results/v15-e15-*`", dep="E05")

E(id="E16", phase="G-D", prio="P3", gpuh=20, ig="Trung bình–cao nếu đạt", q="Tier định dạng gốc (NVFP4/MXFP6/MXFP8, theo cột) có cải thiện so với NVFP4 đồng nhất + byte tương đương không, và chạy MMA gốc trên SM120 không?",
  hyp="H-F1 (A-06).", motiv="Tốc độ thật cho prefill.", pred="ΔNLL −30% ở cùng byte; tốc độ cần đo.", model="Llama-3-8B, Qwen3-8B", data="WikiText-2, zero-shot",
  qcfg="W-only và W4A4-mix; fake-quant trước (độ chính xác), kernel CUTLASS sau", base="NVFP4 đồng nhất, MXFP6 đồng nhất, MicroMix (nếu có code), MR-GPTQ 2509.23202", vars="Tập định dạng, trục",
  hparams="Block 16/32 theo chuẩn", metrics="ΔNLL, bpw thật, tokens/s M ∈ {32,128}", seeds="0,1,2", proc="1) Fake-quant D–R theo định dạng; 2) phân bổ cột; 3) nếu lợi ≥ 0,02 thì mới viết kernel.",
  res="khoảng 20 GPU-h + công kernel", crit="Thành công: H-F1 về độ chính xác; tốc độ ≥ 1,5× FP16 ở M = 32. Thất bại: dừng ở fake-quant, ghi negative.", anal=STAT_PPL, follow="—", art="`results/v15-e16-*`", dep="E05")

E(id="E17", phase="G-A", prio="P0", gpuh=8, ig="Cao (độ tin cậy 70B)", q="Fisher lệch sau AWQ (N15) và GPTQ+rotation 70B kém bất thường (N16) là lỗi pipeline hay hiện tượng thật?",
  hyp="H-AW (A-09); H-ROT: lặp lại rotation+GPTQ trên 8B với offload engine cho cùng kết quả như không offload.", motiv="Hai bất thường chưa giải thích ở 70B.",
  pred="Phần lớn lệch do clipping AWQ; rotation 70B do số học (fp16 overflow) hoặc seed rotation.", model="Llama-3-8B (offload và không), Llama-3-70B (4 lớp)", data="Calib C4",
  qcfg="AWQ (có/không clipping), rotation (2 seed)", base="—", vars="offload, clipping, seed rotation", hparams="—", metrics="L1 tương đối của f, PPL", seeds="0,1",
  proc="1) So Fisher với chuẩn hoá theo s²; 2) kiểm tra bit-exact offload vs không ở 8B; 3) 70B 4 lớp.", res="khoảng 8 GPU-h",
  crit="Thành công: tìm được nguyên nhân (lỗi → sửa và đánh dấu kết quả bị ảnh hưởng; hiện tượng → ghi như phát hiện). Thất bại: không rõ ⇒ ghi giới hạn.", anal="So sánh trực tiếp.",
  follow="Lỗi ⇒ chạy lại các ô 70B bị ảnh hưởng (ưu tiên trước E02).", art="`analysis/AWQ_FISHER_V15.md`", dep="E00")

E(id="E18", phase="G-C", prio="P3", gpuh=30, ig="Cao nếu D-02 dương", q="Mô hình lượng tử có trần majority vote thấp hơn do bias chung không, và dither/seed calibration có nâng trần không?",
  hyp="H-T2 (D-02) rồi H-T1 (D-01).", motiv="Ý tưởng phần lớn NOVEL.", pred="Khoảng cách maj@64 FP − Q ≥ 3 điểm; dither K = 4 giảm ≥ 30%.",
  model="Qwen/Qwen3-1.7B (W3)", data="GSM8K test, MATH-500", qcfg="W3g128: GPTQ (1 bản), GPTQ K seed calibration, RTN làm tròn ngẫu nhiên K seed", base="FP16 (T = 0,6), Q tất định",
  vars="K ∈ {1,2,4,8}, N ∈ {1..64}", hparams="T = 0,6; top-p 0,95", metrics="acc_maj@N, pass@N, phân phối Δp_i", seeds="K seed + 3 seed lấy mẫu",
  proc="1) Pha D-02: 64 mẫu/câu cho FP và Q; 2) nếu bias chung chiếm ≥ 50% mất mát → pha D-01.", res="khoảng 30 GPU-h (L4 đủ)",
  crit="Thành công: H-T1. Thất bại pha 1 ⇒ dừng (ghi negative).", anal="Bootstrap theo câu; mô hình hỗn hợp cho p_i.", follow="Đạt → bài ngắn/dự phòng 2.", art="`results/v15-e18-*`", dep="E00")

E(id="E19", phase="G-B", prio="P2", gpuh=4, ig="Thấp–trung bình (vệ sinh)", q="Chọn act/noact bằng validation E2E nhỏ có loại được thua SmolLM2 không?",
  hyp="H-AO (A-08).", motiv="N3.", pred="Có.", model="SmolLM2-1.7B, Qwen3-1.7B, Llama-3.2-3B", data="Validation: 64 cửa sổ WikiText-2 *train* (tách khỏi test)",
  qcfg="W2g64, W3g64", base="tier act, tier noact, GPTQ best", vars="Quy tắc chọn", hparams="—", metrics="ΔNLL test", seeds="0,1,2", proc="Chạy cả hai, chọn theo validation, báo cáo test.",
  res="khoảng 4 GPU-h", crit="Thành công: không còn ô thua có ý nghĩa. Thất bại: giữ như giới hạn.", anal=STAT_PPL, follow="—", art="`results/v15-e19-*`", dep="E00")

E(id="E20", phase="G-A", prio="P0", gpuh=50, ig="Rất cao (định vị bài)", q="(a) Chỉ xét quy tắc phân bổ (cùng backend GPTQ, cùng sổ byte): output-Fisher + D–R có thắng các quy tắc của FIGFLEX, BAQ, Radio, SliM, CLAQ, OWQ, MixLLM-style không? (b) Tier có cộng thêm được trên backend mạnh không?",
  hyp="H-NOV: tier thắng mọi quy tắc phân bổ khác ở ≥ 2/3 ô mỗi đối thủ; H-S1 (A-05).", motiv="Phần III.2.3: lĩnh vực đông; mức tuyệt đối 2 bit kém.",
  pred="Thắng BAQ/Radio/CLAQ rõ; FIGFLEX-rule gần; backend mạnh: lợi nhỏ hơn nhưng còn ở W3.", model="Llama-2-7B (để so số công bố), Llama-3-8B, Qwen2.5-3B",
  data="WikiText-2 test (ctx 2048), C4-val; zero-shot", qcfg="W3g128, W2g64; sổ byte khớp ±0,002 bpw", base="GPTQ; allocation-rule: FIGFLEX (ρ = Σ((w−q)/U_jj)², ±1 bit), BAQ (½log₂(c/λ) theo cột), Radio (kẹp 0–8 theo nhóm), SliM, CLAQ (outlier ratio), OWQ (cột FP16), MixLLM (4/8 theo feature đầu ra); backend: OmniQuant hoặc TesseraQ-lite (cài từ code công khai, ghi commit)",
  vars="Quy tắc phân bổ; backend", hparams="Theo bài gốc, điều chỉnh tối thiểu để cùng tập bit {2,3,4}; mọi điều chỉnh ghi trong protocol", metrics="ΔNLL, bpw thật (F-03), zero-shot", seeds="0,1,2",
  proc="1) Cài các quy tắc như `alloc_mode` (chỉ đổi điểm số trước knapsack, hoặc quy tắc gốc nếu không phải knapsack); 2) protocol V15-P5; 3) chạy pha (a); 4) cài backend mạnh; 5) pha (b) chỉ W3g128.",
  res="khoảng 50 GPU-h", crit="Thành công: H-NOV và H-S1. Thất bại (kill cho novelty): một quy tắc khác ngang hoặc thắng ⇒ bài chuyển sang 'phân tích + lý thuyết' (A-01/A-02 như đóng góp chính) hoặc chuyển trọng tâm sang bài khám phá.",
  anal=STAT_PPL, follow="Thắng → bảng novelty chính. Backend mạnh nuốt lợi → claim giới hạn ở backend kiểu GPTQ.", art="`results/v15-e20-*`, `protocols/PROTOCOL_V15_P5.md`", dep="E01")

E(id="E21", phase="G-D", prio="P3", gpuh=15, ig="Thấp–trung bình", q="Delta RL có sống sót kém hơn delta SFT dưới W3/W4/NVFP4 không, và hành vi có hồi quy về base không?",
  hyp="H-E1 (E-01).", motiv="Khoảng trống hẹp còn lại.", pred="Sống sót < 50% ở W3 với RL.", model="Qwen3-0.6B-Base ↔ Qwen3-0.6B; deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B ↔ agentica-org/DeepScaleR-1.5B-Preview",
  data="MATH-500, GSM8K", qcfg="RTN, GPTQ ở W3/W4; NVFP4 fake", base="FP16 cả hai", vars="Cặp, bit", hparams="—", metrics="ρ_surv, SNR, KL tới base/RL, acc", seeds="0,1",
  proc="Tính δ, lượng tử, đo.", res="khoảng 15 GPU-h (L4)", crit="Thành công: H-E1. Thất bại: ghi negative.", anal=STAT_ACC, follow="Đạt → E-02.", art="`results/v15-e21-*`", dep="E00")

E(id="E22", phase="G-D", prio="P3", gpuh=30, ig="Trung bình", q="Tier có tổng quát sang MoE (Qwen3-30B-A3B) và giảm lật route không?",
  hyp="H-H1.", motiv="MoE phổ biến.", pred="Thắng GPTQ ở W3.", model="Qwen/Qwen3-30B-A3B", data="WikiText-2, GSM8K", qcfg="W3g128, router FP16", base="GPTQ",
  vars="Trọng số (tần suất route × f)", hparams="Offload engine", metrics="ΔNLL, acc, tỉ lệ lật route", seeds="0,1", proc="Mở rộng `decoder_layers` cho MoE.", res="khoảng 30 GPU-h",
  crit="Thành công: H-H1. Thất bại: ghi giới hạn kiến trúc.", anal=STAT_PPL, follow="—", art="`results/v15-e22-*`", dep="E05")
