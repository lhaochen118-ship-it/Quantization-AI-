EXPS = []
def E(**k): EXPS.append(k)
STAT_PPL = "ΔNLL theo cửa sổ (WikiText-2 test 2048 tok; C4-val 256 cửa sổ); paired bootstrap 10k theo cửa sổ; Holm trong họ giả thuyết; sign test giữa ô; gộp seed bằng DerSimonian–Laird"
STAT_ACC = "Độ chính xác theo câu; McNemar ghép cặp; bootstrap theo câu (10k); 3 seed lấy mẫu; Holm"

E(id="E00", phase="G-A", prio="P0", gpuh=3, ig="Cao (điều kiện cho mọi thứ)",
  q="Pipeline hiện tại (release qlab nhánh GPU) có tái lập đúng số V14 không?",
  hyp="Tái lập Llama-3-8B W3g128 seed 0: tier 7,85 ± 0,02 PPL, GPTQ 9,04 ± 0,05; Fisher trùng từng bit (H-DET).",
  motiv="Mọi kết luận sau phụ thuộc pipeline; repo public, nhiều nhánh.", pred="Đạt (đã có H-DET 34/34).",
  model="meta-llama/Meta-Llama-3-8B (revision ghi SHA)", data="WikiText-2 test; calib C4 train 128 × 2048 (seed 0)",
  qcfg="W3g128, tier_row_fisher_234; best-GPTQ {act, noact}", base="GPTQ act/noact (cùng release)", vars="Không",
  hparams="percdamp 0,01; blocksize 128; ledger 20 bit/hàng", metrics="PPL, ΔNLL, bpw thật, SHA Fisher", seeds="0",
  proc="1) build release từ `qlab/release.py`; 2) chạy job `wq` một ô; 3) so với `results_v14.json`; 4) chạy `test_*.py`.",
  res="RTX PRO 6000 hoặc L4; < 24 GB; khoảng 1,5 h", crit="Thành công: sai khác PPL ≤ 0,5%, SHA Fisher trùng. Thất bại: dừng mọi GPU job, chẩn đoán môi trường (phiên bản torch/transformers).",
  anal="So sánh số trực tiếp.", follow="Đạt → mở hàng đợi P0. Không đạt → khoá phiên bản thư viện, chạy lại.",
  art="`results/v15-e00-*`, log, meta (phiên bản thư viện)", dep="—")

E(id="E01", phase="G-A", prio="P0", gpuh=24, ig="Rất cao (quyết định luận điểm 'Fisher')",
  q="Lợi ích của tier đến từ *output-Fisher* hay chỉ từ việc 'có phân bổ không đều' + sổ byte?",
  hyp="H-CTL: tier thắng (a) random-tier (cùng histogram bit mỗi ma trận, hàng ngẫu nhiên), (b) shuffled-Fisher (hoán vị f trong ma trận), (c) module-heuristic (bit cố định theo loại module, khớp mẫu 70B: v 4, q 2,3, …) với p (Holm) < 0,01 ở ≥ 5/6 ô; oracle-Fisher (Fisher tính trên tập đánh giá) chỉ hơn tier ≤ 20% mức lợi.",
  motiv="N11: reviewer quantization sẽ hỏi đầu tiên.", pred="(a), (b) mất ≥ 70% lợi; (c) giữ 20–50% (vì phần lợi giữa module là thật); oracle gần tier.",
  model="Llama-3-8B; Qwen2.5-3B; Qwen3-4B", data="WikiText-2 test, C4-val; calib C4 128 × 2048",
  qcfg="W3g128 và W2g64 (bpw khớp sổ byte của tier)", base="GPTQ best; tier; 4 control (a)–(d)", vars="Loại phân bổ",
  hparams="Như V14; random-tier: 3 hoán vị ngẫu nhiên khác nhau", metrics="ΔNLL so với GPTQ; tỉ lệ lợi giữ lại = ΔNLL_ctl/ΔNLL_tier", seeds="Calib seed 0,1,2",
  proc="1) Thêm `alloc_mode ∈ {fisher, random, shuffled, module, oracle}` vào job `wq` (chỉ đổi vector trọng số trước knapsack, module-heuristic: giải knapsack với ω bằng hằng số theo loại module bằng trung bình f của loại đó); 2) khoá protocol V15-P1 (giả thuyết + ngưỡng) TRƯỚC khi chạy; 3) chạy 3 mô hình × 2 ô × 5 chế độ × 3 seed (GPTQ & tier dùng lại nếu đã có seed tương ứng); 4) analyze_v15.",
  res="8B: khoảng 1 h/job trên RTX; 3B/4B khoảng 0,4 h; tổng khoảng 24 GPU-h", crit="Thành công: H-CTL đạt. Thất bại (kill cho luận điểm Fisher): shuffled-Fisher giữ ≥ 70% lợi ở ≥ 4/6 ô ⇒ viết lại claim thành 'phân bổ theo phân tán + ledger', hạ A-01 xuống thành phần phụ.",
  anal=STAT_PPL + "; báo cáo tỉ lệ lợi giữ lại với KTC 95%.", follow="Đạt → E05, E20. Module-heuristic giữ > 50% ⇒ nhấn mạnh phần 'giữa module' và kiểm tra trong-module riêng.",
  art="`protocols/PROTOCOL_V15_P1.md`, `results/v15-e01-*`, `RESULTS_V15_E01.md` (do script sinh)", dep="E00")

E(id="E02", phase="G-A", prio="P0", gpuh=18, ig="Cao (claim 70B hiện chỉ 1 seed)",
  q="Kết quả Llama-3-70B W3g128 có lặp lại qua seed calibration không?", hyp="H-70B-S: ΔNLL tier − GPTQ < 0 ở cả seed 1 và 2, DL-pooled KTC 95% không chứa 0; zero-shot ≥ 0.",
  motiv="N12; reviewer LLM sẽ hỏi.", pred="ΔNLL khoảng −0,14 ± 0,02.", model="meta-llama/Meta-Llama-3-70B", data="WikiText-2 test, C4-val, 6 tác vụ zero-shot (như V14)",
  qcfg="W3g128", base="GPTQ (best act), tier (seed 1, 2)", vars="Seed", hparams="Như V14 (offload engine)", metrics="PPL, ΔNLL, zero-shot avg", seeds="1, 2",
  proc="1) Chạy sau E17 (để chắc offload/AWQ không lỗi); 2) 4 job (2 seed × 2 phương pháp), mỗi job 1–4 h; 3) gộp với seed 0.",
  res="RTX PRO 6000 96 GB + 188 GB RAM; khoảng 18 GPU-h", crit="Thành công: H-70B-S. Thất bại: một seed thắng một seed hoà ⇒ báo cáo trung thực, giảm claim 70B xuống 'thường thắng'.",
  anal=STAT_PPL, follow="Đạt → bảng chính bài. Không → điều tra phương sai Fisher 70B (số mẫu calibration).", art="`results/v15-e02-*`", dep="E00, E17")

E(id="E03", phase="G-A", prio="P0", gpuh=8, ig="Cao / rẻ (CPU trước)",
  q="Vì sao 4 bit không lợi, và dịch tập bit có khôi phục lợi không?", hyp="H-BE1/BE2 (§II.8, Mệnh đề V.4).",
  motiv="N1; mở rộng phạm vi lên W4.", pred="Proxy ratio W4{3,4,5,6} ≈ W3{2,3,4}; ΔNLL 8B W4 khoảng −0,02 đến −0,04.",
  model="Pha CPU: 146 job đã lưu `dr_curves.pt`; pha GPU: Llama-3-8B, Qwen3-4B", data="WikiText-2 test, C4-val",
  qcfg="W4g128 với 𝓑 ∈ {{2,3,4}, {3,4,5}, {3,4,5,6}}", base="GPTQ W4g128 best", vars="Tập bit 𝓑",
  hparams="Như V14; D–R cần thêm 5, 6 bit", metrics="Proxy ratio Σ fE(tier)/Σ fE(uni); ΔNLL; bpw", seeds="0,1,2",
  proc="1) CPU: tính lại proxy và cận đối ngẫu trên 146 job với 𝓑 dịch (chỉ có D–R 2–4: ngoại suy 5, 6 bằng 4^{-b} để dự báo — ghi rõ là dự báo); 2) khoá dự báo; 3) GPU: đo D–R thật 2–6 bit và chạy tier với 𝓑 dịch; 4) so dự báo.",
  res="CPU vài giờ; GPU khoảng 8 h", crit="Thành công: ΔNLL W4 < 0 có ý nghĩa ở ≥ 3/4 ô với {3,4,5,6}. Thất bại: hoà ⇒ chốt phạm vi 2–3 bit với giải thích Mệnh đề V.4.",
  anal=STAT_PPL + "; hồi quy ΔNLL theo 4^{-b̄}.", follow="Đạt → thêm cột W4 vào bảng chính; cần kernel 5/6 bit (E15 mở rộng).", art="`analysis/breakeven_v15.py`, `results/v15-e03-*`", dep="E00 (pha GPU)")

E(id="E04", phase="G-A", prio="P0", gpuh=6, ig="Cao / rẻ",
  q="Cấu trúc Kronecker theo module (D-KFAC) và hiệu ứng sink (D-KTOK) có lặp lại ở mô hình lớn hơn không?",
  hyp="H-K0: R² log-cộng tính trung vị ≥ 0,9; var hàng của o/down < 0,2 × var cột; năng lượng gradient token 0 của k/v ≥ 50% — trên ≥ 3/4 mô hình.",
  motiv="Nền cho A-01, A-04, A-07 trước khi đầu tư.", pred="Lặp lại ở Llama (sink mạnh), có thể yếu hơn ở Phi.",
  model="Qwen3-4B, Llama-3-8B, Qwen2.5-3B, Phi-3.5-mini; Llama-3-70B (4 lớp mẫu)", data="WikiText-2 train 32 × 2048 + C4 32 × 2048",
  qcfg="Không lượng tử (chẩn đoán); damage ratio dùng RTN 3 bit g128", base="—", vars="Mô hình, miền, độ dài chuỗi (512/2048)",
  hparams="Như `kfac_sep.py`/`kfac_tok.py` (Phụ lục E)", metrics="R²_add, R²_kfac, var hàng/cột, damage ratio, Jaccard top-12%, share_g_tok0, vị trí các sink khác (top-5 token theo năng lượng g)", seeds="0,1",
  proc="1) Port `kfac_sep.py` sang qlab job `diag_kfac` (GPU, bf16 forward, fp32 tích luỹ); 2) 70B: chỉ lớp 0, 20, 40, 79; 3) báo cáo theo module.",
  res="L4 đủ cho ≤ 8B; 70B trên RTX; khoảng 6 GPU-h", crit="Thành công: H-K0. Thất bại: cấu trúc không lặp lại ⇒ bỏ chế độ `auto` của A-01, giữ tier_slim thực nghiệm.",
  anal="Thống kê mô tả theo module; bootstrap theo lớp.", follow="Đạt → E05, E06. Sink ở nhiều vị trí ⇒ A-07 dùng phát hiện sink theo năng lượng.", art="`results/v15-e04-*`, `analysis/KFAC_V15.md`", dep="E00")

E(id="E05", phase="G-B", prio="P1", gpuh=30, ig="Cao",
  q="Chọn trục theo module (KRONOS-2D auto) có bằng/hơn 2-D đầy đủ và tier đơn ở cùng byte không? Lợi của 2-D có nằm ở o/down không?",
  hyp="H-K1, H-K2 (A-01).", motiv="Cơ chế cho [VSF] H-2D; sửa cảnh báo N15 (chưa cùng byte).", pred="auto ≈ grid (±0,01), cả hai < tier; ≥ 60% phần giảm proxy ở o/down.",
  model="Llama-3-8B, Qwen2.5-3B, Qwen3-4B", data="WikiText-2 test, C4-val, zero-shot 6 tác vụ", qcfg="W3g128, W2g64; bpw khớp chính xác (sửa ledger để mọi phương pháp ±0,002 bpw)",
  base="GPTQ, SliM-LLM, tier, tier_slim (grid), KRONOS-auto, KRONOS-col-only (o/down) + row (phần còn lại)", vars="Phương pháp phân bổ", hparams="τ_hi = 4, τ_lo = 1/4 (khoá trước)",
  metrics="ΔNLL, bpw thật, đóng góp proxy theo module", seeds="0,1,2",
  proc="1) Cài chế độ `auto` trong `tier_slim.py`; 2) protocol V15-P2 khoá; 3) chạy; 4) phân rã proxy theo module.",
  res="khoảng 30 GPU-h", crit="Thành công: auto không kém grid quá 0,01 và thắng tier ở ≥ 5/6 ô cùng byte. Thất bại: grid thắng rõ ⇒ dùng grid, bỏ claim 'trục theo module' khỏi phương pháp (giữ làm phân tích).",
  anal=STAT_PPL, follow="Đạt → A-06 (E16) có cơ sở. Phân rã module xác nhận ⇒ hình 'where the bits go'.", art="`results/v15-e05-*`", dep="E01, E04")

E(id="E06", phase="G-B", prio="P1", gpuh=10, ig="Cao / rẻ",
  q="Bảo vệ KV của sink có giảm Fisher hiệu dụng của k/v và giải phóng bit hữu ích không?",
  hyp="H-S2 (A-07): Fisher k/v (trừ sink) giảm ≥ 5×; tier tái phân bổ cho ΔNLL thấp hơn ≥ 0,02 ở W3 cùng byte; bonus: KV K2 + sink FP16 giảm ΔNLL ≥ 30%.",
  motiv="D-KTOK [PRE] 89–90%.", pred="Giảm Fisher 5–10×; lợi 0,01–0,04.", model="Pha CPU: Qwen3-0.6B/1.7B; GPU: Llama-3-8B, Qwen3-4B",
  data="WikiText-2 test (cửa sổ có token đầu cố định = BOS nếu tokenizer có), C4-val", qcfg="W3g128, W2g64; KV K2V4 per-channel",
  base="tier (Fisher đầy đủ); tier-sinkmask không có sink FP16 (control: phải *xấu đi*); IntactKV-style cho KV", vars="sink_protect on/off; số sink (1, 4)",
  hparams="Sink = token có năng lượng g k/v lớn nhất (thường token 0)", metrics="Fisher share, bit trung bình k/v, ΔNLL, bpw (kèm 128 KB sink)", seeds="0,1,2",
  proc="1) CPU: tái phân bổ trên 0,6B/1,7B; 2) GPU: cài mask sink trong `output_fisher` + precompute sink KV; 3) đánh giá với sink FP16 chèn vào cache.",
  res="CPU vài giờ; GPU khoảng 10 h", crit="Thành công: H-S2. Control (mask không có sink FP16) phải xấu đi ≥ 0,05 (kiểm tra cơ chế). Thất bại: lợi < 0,01 ⇒ giữ như quan sát.",
  anal=STAT_PPL, follow="Đạt → thành phần của phương pháp chính + một hình cơ chế.", art="`results/v15-e06-*`", dep="E04 (GPU)")

E(id="E07", phase="G-B", prio="P1", gpuh=45, ig="Rất cao (lập luận là trọng tâm 2027)",
  q="Lợi của tier có chuyển sang lập luận sinh dài khi calibration đúng miền không?",
  hyp="H-RS (A-10): tier thắng GPTQ cùng calibration, cùng byte trên GSM8K và MATH-500 ở W3g128 ≥ 2 điểm (pooled), không thua ở mô hình nào.",
  motiv="N13, TQ-X6; FORQ V10 cho thấy miền calibration quyết định.", pred="+1 đến +4 điểm; tỉ lệ cắt cụt giảm.",
  model="Qwen/Qwen3-4B (non-thinking, CoT prompt), Qwen/Qwen3-8B, deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", data="GSM8K test 1319; MATH-500; calib: (i) C4, (ii) GSM8K/MATH train, (iii) trace tự sinh bởi FP16 (256 trace)",
  qcfg="W3g128 (chính), W4g128 (sanity)", base="GPTQ, AWQ, tier; mỗi phương pháp × 3 calibration", vars="Phương pháp × calibration",
  hparams="Greedy và T = 0,6 (4 mẫu); max_new 2048 (Qwen3) / 8192 (R1-Distill); prompt GSM_SUFFIX của qlab", metrics="Acc, tỉ lệ cắt cụt, độ dài trung bình, first-fork vị trí (với E08)", seeds="Calib 0,1,2",
  proc="1) Sinh trace FP16 (calibration iii) một lần, lưu; 2) protocol V15-P3; 3) chạy; 4) trích đáp án bằng `extract_answer`.",
  res="Sinh dài tốn: R1-Distill 7B 8k token × 500 câu khoảng 3 h/job trên RTX; tổng khoảng 45 GPU-h", crit="Thành công: H-RS. Thất bại: tier ≈ GPTQ khi calibration đúng miền ⇒ claim bài chỉ ở PPL/zero-shot; chuyển trọng tâm sang bài khám phá.",
  anal=STAT_ACC, follow="Đạt → bảng lập luận trong bài chính. Cắt cụt chiếm phần lớn lỗi ⇒ B-05.", art="`results/v15-e07-*`, trace FP16 (không đưa vào repo nếu > 50 MB; ghi SHA)", dep="E01")
