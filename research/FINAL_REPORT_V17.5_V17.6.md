# Báo cáo cuối: V17.5 CKVC và V17.6 CellGuard (11–13/12/2026)

Đây là bản tổng kết bàn giao của khung chat chạy hai track, 11/12 09:00 → 13/12 02:00 UTC. Nó **gom và trỏ tới** nguồn chi tiết, không thay thế chúng:

| Track | Kết quả chi tiết | Quyết định | Tiền đăng ký |
|---|---|---|---|
| V17.5 | `V17.5_CKVC/RESEARCH_FINDINGS.md` | `V17.5_CKVC/DECISION_LOG.md` | trong D-175-04, D-175-19 |
| V17.6 | `V17.6_CellGuard/RESEARCH_FINDINGS.md` | `V17.6_CellGuard/DECISION_LOG.md` | `V17.6_CellGuard/PREREG_E12.md` |

Danh sách job và giờ máy: `*/EXPERIMENT_REGISTRY.csv`, `*/GPU_RESOURCE_LEDGER.csv` (sinh lại từ `ops/state_anon.json` ngày 13/12).

Kinh nghiệm rút ra nằm ở `experience_faults/` và `experience_good/`, tra bằng ID QR-* và NEW-20261212-*.

---

## 0. Kết luận một đoạn
- **V17.6: có kết quả đủ cho bài NeurIPS, với claim đã thu hẹp.**
  - Claim: một gauge theo kênh, tối ưu đúng hàm mục tiêu lượng tử (coord_scan), áp **sau** phép quay (rot_cg), giảm mạnh lỗi còn lại của rotation.
  - Phạm vi: lượng tử W/A tĩnh per-tensor, W6A6 trên toàn bộ linear.
  - Kiểm định tiền đăng ký (E12, đóng băng ở `e6f75850`) trên 2 model **chưa từng dùng khi phát triển**, thuộc 2 họ mới: **ĐẠT 2/2**.
    - Mistral-7B: −92%.
    - OLMo-2-7B: −26%.
  - Downstream xác nhận (bảng ở §2.3).
  - W4A4 tĩnh: mọi phương pháp đều sập ở 7B → ghi thành hạn chế.
- **V17.5: kết quả âm ở tầng downstream.**
  - CKVC giảm lỗi attention output và cơ chế được hiểu rõ (MI-175-4).
  - Nhưng ở K2V2 không có lợi ích downstream bền vững:
    - NIAH giảm 6.5 pp;
    - lợi NLL wiki đảo dấu trên seed mới;
    - guard truy xuất không cứu được.
  - Claim thu hẹp. Đề nghị **dừng chi GPU** cho V17.5.

---

## 1. V17.5 CKVC (Causal Key–Value compensation cho KV cache)

### 1.1 Câu hỏi
Sai số Key sau lượng tử có bù được bằng cách chọn mã Value hợp lệ (cùng lưới, cùng số byte) hay không? Phần bù có chuyển giao tới query tương lai không?

### 1.2 Kết quả chính (theo gate)
**G0 admission: PASS 3/3 model.**

**G1 cơ chế:**
- PASS trên họ Qwen ở cặp bit đăng ký: near −29…−33%.
- Llama chỉ đạt ở K2V3 (K2V2 −12%, dưới ngưỡng 15%).
- E07 (chuyển giao sang họ khác) **KILL**.

**G2 guard nhân quả (proxy held-out):** **KILL**. Không hơn gate ngẫu nhiên, còn kém no-guard. ck_gfit không guard thì luôn không thua RTN.

**G3 end-to-end NLL (E04):**
- Qwen3-4B: PASS, −0.017 nats ở K2V2.
- Qwen3-1.7B: ≈0.
- Llama với ck_prefix: FAIL, **hại** +0.024 ở K2V2.
- **MI-175-4** giải thích vì sao: NLL end-to-end theo dấu của tỉ lệ lỗi trên **query xa**.
- Dự đoán từ MI-175-4 được xác nhận bằng E04-mix: proxy mix (prefix + dictionary + key-probe) **hết hại trên Llama** (K2V2 −0.0087) và có lợi ở 9/9 ô. Phương pháp được **khoá thành ckvc_mix**.

**E08 ngữ cảnh 8K:** MI-175-4 vẫn đúng. Hai job 16K chết vì OOM (QR-G03) và bị loại.

**E05 task, gộp 3 model × 2 seed:**

| | K2V2 | K2V3 |
|---|---|---|
| NIAH | **−6.5 pp [−12.0, −0.9]** | −2.8 pp |
| GSM8K | **+6.3 pp [+0.4, +12.1]** | −1.3 pp |
| NLL wiki | −0.009…−0.012 (CI < 0 trên 3 model) | — |

Kết luận E05: G3 ở K2V2 = DEFER, K2V3 = HOLD.

**E05g-dev, guard truy xuất (τ trên attention đỉnh của proxy, chỉnh 1 lần trên dev, seed 100):**
- Không τ nào đạt luật chọn đã cố định trước.
- ckvc_mix **mất lợi NLL wiki trên seed mới**: +0.011 và +0.002 (tức tệ hơn RTN).
- Guard đóng băng 43–99.6% token, nên gần như không làm gì.
- Vì vậy không chạy E05g test (tiết kiệm 6 job). Xem D-175-20.

### 1.3 Giả thuyết: trạng thái cuối
| ID | Giả thuyết | Trạng thái |
|---|---|---|
| H175-1 | Phần lớn sai số đọc Key biểu diễn được bằng đổi mã V ±1 | ỦNG HỘ trên tập fit |
| H175-2 | Chuyển giao near/far ≥15% trên ≥2 họ | MỘT PHẦN: chỉ Qwen; Llama dưới ngưỡng ở K2V2 |
| H175-3 | Query tập trung (sharp / truy xuất) chuyển giao kém | ỦNG HỘ: NIAH giảm ở E05; MI-175-5 |
| H175-4 | Guard nhân quả tốt hơn gate ngẫu nhiên | BÁC BỎ (G2 KILL) |
| H175-5 | Cản trở chuyển giao = độ phân tán của ȳ_rest theo query | ỦNG HỘ về cơ chế (MI-175-1, MI-175-4) |
| H175-6 | MSE cục bộ → ΔNLL ≤ −0.01 hoặc lợi task, không hồi quy task | BÁC BỎ ở K2V2 (NIAH giảm, NLL không ổn định theo seed) |

### 1.4 Suy luận (MI-175-5 trong `V17.5_CKVC/MATHEMATICAL_INSIGHTS.md`; trạng thái 30 ý tưởng mỗi track: `RESEARCH_IDEA_REGISTRY.csv`)
- Bù theo trung bình proxy tối ưu cho **readout khuếch tán** (mô hình ngôn ngữ, suy luận). Nó làm mờ **readout nhọn, hiếm** (truy xuất chính xác).
  - Bằng chứng: các mẫu NIAH sai đều là câu diễn đạt lại trơn tru thay vì đúng chuỗi số.
  - Đây là đánh đổi nội tại của mọi objective attention-weighted theo proxy trung bình. Không phải lỗi cài đặt.
- Bootstrap theo item trên 8 cửa sổ của 1–2 seed **đánh giá thấp phương sai theo seed** (QR-R02).
  - Lợi NLL −0.009 nhỏ cỡ nhiễu giữa các seed.
  - Mọi claim NLL < 0.02 nats cần lặp lại trên seed mới.
- Kết quả âm này đã được prior art cảnh báo: Liu et al. 2608.00902 §4.3 (refit không tự có lợi khi proxy không hoàn hảo). Audit xếp đây là rủi ro mạnh nhất, nhưng không có phép thử sớm (QR-R05).
- Objective của CKVC trùng Attention Matching §3.2 (audit G1). Đóng góp chỉ có thể là phiên bản rời rạc zero-rate cộng phân tích chuyển giao. Phần này đã có, nhưng kết quả downstream âm.

### 1.5 Hướng đề xuất (chỉ mở nếu chủ dự án muốn; hiện **không chi GPU**)
1. Viết thành **negative / mechanism paper**: "compensation không chuyển thành lợi downstream". Có định lý MI-175-1, đo MI-175-4 (query xa quyết định NLL), bản đồ thất bại sharp-vs-diffuse.
2. Nếu muốn thử tiếp, tiền đề bắt buộc là **bootstrap theo seed × cửa sổ**, ≥5 seed, rồi mới đo lợi NLL. Lợi hiện tại có thể bằng 0.
3. Ý tưởng chưa thử: chỉ bù trên các head có entropy attention cao (head khuếch tán), để nguyên head truy xuất. Phải tiền đăng ký luật chọn head trên dev.
4. Đối chứng sửa phía Key (kq_mix, kiểu SQuat) đã có trong E02. Nếu mở lại, so trên cùng E05 task.

---

## 2. V17.6 CellGuard (gauge / cell geometry cho lượng tử W/A)

### 2.1 Hành trình claim (thứ tự quyết định)
1. **Synthetic (handoff):** gauge tối ưu trên fit có khoảng cách calibration và hại khi dịch phân phối.
2. **CellSweep không phải thuật toán mới** (≈ PiSO áp cho hệ số SmoothQuant / OS+; D-176-07). Dùng làm công cụ đo.
3. **PopCell (objective population): KILL** (D-176-12).
   - Toy âm tính.
   - Optimism iid gần như đóng ở n = 8192 token: 0.018 và 0.013 trên 2 model Qwen.
   - Lệch miền (math/code) mới là hiệu ứng thật.
4. **G2 PASS** (D-176-13): gap và lợi ích tái lập trên 2 họ; balance không thắng.
5. **Lỗi protocol E05/E05b** (QR-R01, D-176-15): scale clip theo percentile làm sụp model kể cả ở W8A8. Đã sửa sang absmax (E05c).
6. **E05c:** W4A4 down-only tĩnh sụp với mọi phương pháp. CellGuard giảm 58–78% excess ở W6 trên họ Qwen. Llama sụp cả ở W8 → G4 FAIL.
7. **PIVOT E05d:** giữ FP **1 lớp down_proj có max|x| lớn nhất** (luật k=1, tự chọn từ calib).
   - Hết sụp.
   - **G4 PASS 4/4 model, 2 họ** (D-176-22/23).
   - Ablation k=2: lợi ở W8 gần như mất → lợi ích tập trung ở bit thấp và lớp outlier.
8. **E06a:** phép quay ngẫu nhiên đơn thuần **thắng CellGuard 4–20×**.
   - Claim "CellGuard độc lập" FAIL.
   - **Thu hẹp claim:** gauge đúng mục tiêu, áp sau rotation, là phần **bổ sung** cho rotation.
   - rot_cg thắng rot ở 8/8 lần chạy: W6 −30…−87%; smoothT trên rotation ≈ 0.
9. **E06b:** W4/W5 + rotation: rot_cg thắng rot ở 8/8 ô, W4 −42…−90%. Llama W4: 4.12 → 0.43, tức gauge kéo model ra khỏi sập.
10. **E06c, baseline học được** (lrot kiểu SpinQuant, flat kiểu FlatQuant-lite, omni kiểu OmniQuant-lite):
    - rot_cg thắng **baseline mạnh nhất** ở 8/8 ô: W6 −15…−84%, W4 −34…−63%.
    - Gauge **cộng dồn** được trên lrot và flat (flat_cg −43…−51%).
    - lrot-lite thường kém chính phép quay khởi tạo của nó; omni-lite sập.
    - → Phải ghi rõ "lite". flat là baseline mạnh đáng tin cậy.
11. **E07, toàn bộ linear** (q/k/v, o, gate/up, down):

    | Model | W8 | W6 (s40 / s41) | W4 (s40 / s41) |
    |---|---|---|---|
    | Qwen3-1.7B | −29% | −42 / −42% | −52 / −43% |
    | Qwen3-4B | −71% | −30 / −33% | −45 / −41% |
    | Qwen2.5-3B | −88% | −83 / −80% | −72 / −70% |
    | Llama | **+34%** (tuyệt đối +0.005) | −43 / −74% | −15 / −63% |

    - W6/W4 đạt 16/16 ô; W8 đạt 3/4.
    - Llama dao động mạnh theo seed.
12. **E10 downstream** (W6A6 all-linear, 6 task zero-shot, n = 2999, cộng GSM8K):
    - rot_cg − rot: +0.5…+2.7 pp, có ý nghĩa ở 3/4 model.
    - flat_cg − flat: +1.9…+3.3 pp, có ý nghĩa ở 4/4 model.
    - GSM8K: Qwen2.5 +12…+16 pp.
13. **E11 độ trễ** (PyTorch, không fuse, RTX PRO 6000):
    - gauge ×1.05–1.20; xoay dense ×1.5–1.9; Kronecker ×1.2–1.9.
    - Gauge **gộp được vào trọng số** khi triển khai, nên chi phí thực ≈ 0.
    - Không có GEMM INT4; `_int_mm` INT8 chậm hơn fp16 → **không claim tăng tốc**.
14. **E05e, chẩn đoán calib trộn web/math/code:**
    - Nguyên nhân bất ổn: lớp giữ FP của setting trộn phụ thuộc mẫu con (lớp 16 hoặc lớp 6 tuỳ seed). Code cũ lại dùng lớp chọn theo pool web.
    - Chọn lại theo từng setting → 4/4 lần chạy ổn định (D-176-33).
    - Setting trộn chỉ đưa vào phụ lục.
15. **E12, kiểm định tiền đăng ký trên model mới** (§2.3): **ĐẠT 2/2**.

### 2.2 Bảng kết quả chính rút gọn (excess NLL so với FP, iid, càng thấp càng tốt)
| Thực nghiệm | Phạm vi | Kết quả |
|---|---|---|
| E06a (W6, down_proj) | 4 model × 2 seed | rot_cg so với rot: −30…−87% |
| E06b (W4/W5, down_proj) | 4 model | W4 −42…−90%, W5 −61…−74% |
| E06c (so baseline học được) | 4 model × W4/W6 | thắng baseline mạnh nhất 8/8 |
| E07 (toàn bộ linear) | 4 model × 2 seed | W6/W4 16/16, W8 3/4 |
| E10 (zero-shot) | 4 model | rot_cg +0.5…+2.7 pp; flat_cg +1.9…+3.3 pp |
| **E12 (model mới, tiền đăng ký)** | Mistral-7B, OLMo-2-7B × 3 seed | **ĐẠT 2/2** |

### 2.3 E12: kết quả cuối
Thiết kế:
- Code đóng băng ở commit `e6f75850`.
- Baseline so sánh = mạnh nhất trong {rot, lrot, flat}, chọn **trên chính cửa sổ test** (thận trọng: thuận lợi cho baseline).
- Seed 100/101/102, 12 cửa sổ/seed.

| Model | Baseline mạnh nhất | rot_cg | Chênh lệch [95% CI] | Giảm | Kết luận |
|---|---|---|---|---|---|
| Mistral-7B-v0.3 | rot +0.164 | +0.013 | −0.151 [−0.185, −0.119] | 92% | ĐẠT |
| OLMo-2-1124-7B | rot +0.267 | +0.199 | −0.068 [−0.080, −0.054] | 26% | ĐẠT |

- Excess W6 của mọi phương pháp:
  - Mistral: rot_cg 0.013, rot 0.164, lrot 0.351, flat 0.522.
  - OLMo: rot_cg 0.199, rot 0.267, lrot 0.295, flat 0.383.
- **W4A4 (tiêu chí phụ): TRƯỢT** theo luật sập (excess ≥ 0.5) với mọi phương pháp.
  - rot_cg vẫn giảm mạnh: Mistral −40% (flat 5.01 → 2.98), OLMo −48% (rot 4.74 → 2.48).
- **Downstream** (rot_cg − rot, seed 100):

  | Model | Zero-shot gộp | GSM8K |
  |---|---|---|
  | Mistral | +2.1 pp [+1.0, +3.2] | +17 pp (0.28 → 0.45; FP 0.43) |
  | OLMo | +5.9 pp [+4.2, +7.7] | +46 pp (0.12 → 0.58; FP 0.79) |

  - So với lrot và flat, rot_cg còn thắng rõ hơn trên zero-shot gộp: Mistral +2.2 / +5.1 pp; OLMo +11.6 / +11.7 pp; CI > 0 ở mọi cặp.
  - Output phân tích lưu trong `V17.6_CellGuard/results/ANALYSIS_E12*.txt` và `ANALYSIS_E10.txt`.
  - Mistral W6A6 rot_cg gần như bằng FP: zero-shot 0.752 so với 0.755.
  - OLMo còn cách FP: −7 pp zero-shot, −21 pp GSM8K.

### 2.4 Giả thuyết: trạng thái cuối
| ID | Giả thuyết | Trạng thái |
|---|---|---|
| H176-1 | Gauge tối ưu theo calib bị overfit, optimism tăng theo độ phân giải | MỘT PHẦN: có optimism ở n nhỏ, nhưng **đóng ở n = 8192** |
| H176-2 | Gauge tối ưu theo calib gây hại khi dịch miền (math/code) | MỘT PHẦN: optimism lệch miền không giảm theo n; nhưng sau rotation, rot_cg lợi cả math và code |
| H176-3 | PopCell giảm ≥10% lỗi held-out | KILL (D-176-12) |
| H176-4 | Guard theo miền cải thiện miền tệ nhất | HOLD: E02/E04 PASS Qwen3-4B và Qwen2.5, FAIL Qwen3-1.7B và Llama; không theo đuổi tiếp |
| H176-5 | Lợi MSE cục bộ → lợi NLL toàn model | ỦNG HỘ, với protocol absmax + k=1 (E05d), sau rotation (E06–E07) và trên model mới (E12) |
| H176-6 | Gauge tối ưu cho scale tĩnh không chuyển sang per-token động | ỦNG HỘ: ở chế độ động gauge không lợi / có hại → claim chỉ cho chế độ tĩnh |
| H176-7 (mới) | Gauge đúng mục tiêu bổ sung cho mọi transform (rot / lrot / flat) | ỦNG HỘ (E06c, E07b, E10, E12) |

### 2.5 Suy luận / cơ chế (giả thuyết, chưa chứng minh; bản chính thức: MI-176-3 trong `V17.6_CellGuard/MATHEMATICAL_INSIGHTS.md`)
- **Rotation và gauge giải hai việc khác nhau.**
  - Rotation trải đều outlier giữa các kênh: một biến đổi trực giao, không nhìn hàm mục tiêu.
  - Gauge (đường chéo, gộp được) tối ưu **chính xác** lỗi lượng tử của lớp, với scale tĩnh cố định, trên dữ liệu thật.
  - Sau rotation vẫn còn cấu trúc theo kênh mà chỉ objective thật mới thấy. Bằng chứng: smoothT, tức gauge theo heuristic, ≈ 0 trên nền rotation.
- **Vì sao lớn nhất ở bit thấp và ở lớp outlier:** lỗi lượng tử bị chi phối bởi vài kênh cực trị. Bằng chứng: ablation k=2 ở E05d làm mất phần lớn lợi W8.
- **Vì sao OLMo được lợi ít hơn Mistral:**
  - Một khả năng: checkpoint gốc fp32 được cast sang bf16 (ghi trong manifest), làm dịch FP ref.
  - Khả năng khác: OLMo có nhiều lớp outlier hơn, nên k=1 không đủ.
  - Chưa kiểm. Thử k=2 hoặc fp32 trên 1 lớp.
- **Biến thiên theo seed ở Llama** (W4 −15% so với −63%): lớp giữ FP và scale absmax là thống kê cực trị của mẫu calib. Cùng cơ chế với E05e.

### 2.6 Giới hạn cần ghi trong paper
- Baseline học được là bản **lite** (100–150 bước, objective lỗi lớp). Chưa so với SpinQuant / FlatQuant / OmniQuant / QuaRot **chính thức**.
- Chỉ đo chế độ W/A tĩnh per-tensor. Chế độ per-token động không lợi.
- W4A4 tĩnh sập ở 7B với mọi phương pháp.
- Luật k=1 giữ FP một down_proj; chi phí bộ nhớ nhỏ nhưng phải nói rõ.
- Không có số tăng tốc thật (chưa fuse kernel, chưa có GEMM INT4).
- Model ≤ 7B; mỗi model 2–3 seed. Downstream E12 chỉ 1 seed.

### 2.7 Hướng phát triển đề xuất (theo ưu tiên)
1. **Baseline chính thức (bắt buộc cho NeurIPS):**
   - SpinQuant (R1/R2 học đầy đủ), FlatQuant chính thức, QuaRot (Hadamard), OmniQuant chính thức.
   - Mỗi baseline thêm "+cg" để chứng minh gauge cộng dồn.
   - Ước tính ~4 model × 4 baseline × 2 seed ≈ 32 job RTX (~8 h/job).
2. **Đẩy xuống W4:**
   - per-group activation scale (g = 128);
   - W4A8 và W4A4-per-token;
   - kết hợp GPTQ cho trọng số (rot_cg + GPTQ);
   - định dạng MXFP4 / NVFP4.
   - Câu hỏi: gauge có còn lợi khi scale không còn per-tensor không? (H176-6 gợi ý là giảm.)
3. **Hệ thống:**
   - gộp gauge vào trọng số offline, đo trên kernel INT8 / INT4 thật (CUTLASS / Marlin);
   - báo cáo chi phí calib (coord_scan, GPU-phút).
4. **Quy mô:**
   - Llama-3.1-8B, Qwen3-14B, một model ~30B / 70B (đã có hạ tầng 70B từ qlab V14);
   - thêm seed cho Llama để giải thích phương sai.
5. **Lý thuyết:**
   - vì sao gauge đường chéo còn lợi sau phép quay trực giao;
   - liên hệ cell geometry (MI-176-*) với cấu trúc outlier còn lại;
   - định lượng phần lỗi theo kênh mà rotation không xử lý.
6. **OLMo:** kiểm k=2 và kiểm FP ref fp32 để hiểu khoảng cách với FP.
7. **Downstream:** E12 thêm seed 101/102, so cả flat_cg, thêm MMLU.

---

## 3. Vận hành: số liệu và bài học
- **Giờ GPU (tổng wall-time job GPU, mỗi job 1 GPU):** V17.5 ≈ 102 h, V17.6 ≈ 150 h.
- **Trạng thái job:** 131 DONE, 7 KILLED (E05/E05b của V17.6 vì sai protocol), 2 CODE_FAIL (E08 16K OOM).
- **Tài khoản:**
  - k01–k07 là RTX; t01 chỉ có T4.
  - k08–k10 đã trả lại chủ dự án: launcher khoá cứng, không nạp token, không có phiên nào.
  - Không chạy phiên CPU.
- **Launcher `ops/kq.py`:**
  - Plan chỉ nạp lúc khởi động, nên đổi plan phải khởi động lại.
  - Đọc lại trạng thái từ file khi khởi động: khởi động lại nhiều lần (11–12/12), không lần nào đẩy trùng.
  - `@OWN:<slug>` trỏ tới dataset của tài khoản chủ mà không ghi username vào repo.
- **Sự cố và cách làm hay đã ghi:**
  - Launcher chết khi worker khởi động lại: QR-P01, QR-P02.
  - Lỗi protocol percentile clip: QR-R01.
  - Phương sai theo seed: QR-R02.
  - Chọn lớp FP theo setting: QR-R03.
  - Baseline lite: QR-R04.
  - Lỗi code nhỏ: QR-C02, QR-C03.
  - Tài sản model 7B: QR-D01, QR-D02.
  - Dataset Kaggle đang xử lý: QR-A05.
  - Audit nêu rủi ro mà không thử sớm: QR-R05.
  - Thời gian chạy thực tế theo gói: `ops/README.md`.
  - Launcher chưa cài quy tắc huỷ RTX sau 35 phút xếp hàng (E12 chờ 1,4 giờ): QR-A06.
  - Quy tắc vận hành chủ dự án đặt trong khung chat này: `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`, mục cuối.
  - Cách làm hay: NEW-20261212-1 … 8. Vận hành chi tiết: `ops/README.md`. Phân tích novelty sau khi thu hẹp: `V17.6_CellGuard/NOVELTY_ANALYSIS.md` §9.
- **Tài sản Kaggle công khai mới (tài khoản k01):**
  - `qr-ho-mistral7b`, `qr-ho-olmo7b` (model kiểm định, có manifest).
  - `@EVAL` (split benchmark công khai cho E10).

## 4. Trạng thái đóng (13/12 ~06:15 UTC)
- Không còn job Kaggle nào chạy hoặc chờ. Launcher đã dừng.
- Tác vụ hẹn giờ đã xoá theo yêu cầu chủ dự án.
- Checklist bổ sung rút từ khung chat này: `quy_tac_toi_uu/CHECKLIST.md`, mục cuối.
- Quyết định đóng: D-176-37, D-175-21.
