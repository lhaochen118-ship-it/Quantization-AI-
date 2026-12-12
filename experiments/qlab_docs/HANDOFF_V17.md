# HANDOFF V17 — Phân bổ bit theo hàng bằng Fisher (tier), "Beyond Robust Fisher"

_Viết 12/12/2026 sau khi V17 chạy xong 131/131 job; cập nhật lần cuối 12/12/2026 tối (thêm H-E02 = V17-A10, H-E02b = V17-N7, gate E09, gộp toàn bộ hướng phát triển vào §7–§8, 2 Kaggle dataset dump công khai). Tài liệu này là điểm vào cho phiên kế tiếp: đọc file này trước, rồi tra chi tiết theo ID (`grep -rn "<ID>" experience_* positive_findings negative_findings`)._

**Mọi hướng phát triển đề xuất** (A0–A6, B1–B5, việc CPU C1–C4, thí nghiệm PDF chưa chạy, rủi ro dữ liệu) gom ở **§7 (B, C, E chưa chạy, dữ liệu) và §8 (A0–A6)** của chính file này.

Nhánh: `claude/trusting-euler-xidv0f` = `17` = `tier-row-fisher-mixed-precision` (cùng nội dung, nhánh cuối đặt theo hướng nghiên cứu).

---

## 0. Tóm tắt một trang

**Phương pháp chính (tier):** chia bit không đều theo **từng hàng** (output channel) của mỗi ma trận trọng số. Mỗi hàng r có điểm Fisher f_r (độ nhạy đầu ra) và đường cong lỗi GPTQ đo thật E_r(b) ở b ∈ {2,3,4}. Chọn bit cho mọi hàng bằng Lagrange/knapsack để tối thiểu Σ f_r·E_r(b_r) dưới một ngân sách byte cố định. Lượng tử bằng GPTQ với bit riêng của từng hàng.

**Trạng thái bằng chứng (đến hết V17):**

| Kết luận | Mức tin | ID |
|---|---|---|
| Tier thắng GPTQ cùng byte ở 2–3 bit trên nhiều họ; giữ ở 70B | Cao | TQ-P1, TQ-P2, H-70B, V15-P6 |
| Tier tổng quát sang 3 họ mới **không chỉnh gì**: 18/18 ô thắng GPTQ có ý nghĩa (W3 +0,033, W2 +0,315 nats) | Cao | V17-A9 |
| `tier_slim` (tier × SliM, 2-D) thắng SliM-LLM 4/4 ô; tier đơn thua SliM ở Qwen2.5-3B W2 | Cao | H-2D, H-SLIM |
| Lợi PPL chuyển thành zero-shot (7/8 ô; 70B +2,70 điểm, 6/6 tác vụ) | Cao | V12-HZ, H-70B-ZS |
| Kernel bit trộn ngang uniform ở decode M = 1; chậm hơn ở M ≥ 8 | Trung bình | H-SPEED (+/−) |
| Seqnorm (β = 1) sửa Qwen3 nhưng không an toàn ở W2 | Cao | V16-P5, V16-N4, V17-N1 |
| Lỗi W2 của seqnorm là **phần finite-bit** (tương tác bậc cao), không phải lỗi estimator | Cao (2 họ) | V17-A4 |
| Mọi estimator "bền" cố định đều có ô thua tier 0,12–0,25 nats | Cao | V17-N2, V17-N4 |
| Bộ chọn β trên A: tốt ở W1 nhưng **trượt Gate C** trên họ mới (1 ô thua có ý nghĩa) | Cao | V17-A2, V17-N6 |
| FAR (tìm kiếm cục bộ bằng NLL thật) không đạt gate → kill | Cao | V17-N5 |
| DARQ (lọc ứng viên bằng UCB proxy) rẻ nhưng không đủ giữ lợi ích | Trung bình | V17-A5, V17-N6 |
| Δ_dec chỉ là chỉ báo tốt ở Qwen (Q4B ρ 0,95, Q25 0,93); vô dụng hoặc ngược dấu ở Llama và họ mới (L8 −0,29, M7 −0,54) → không phải decision law | Trung bình (hồi cứu) | V17-A10 |
| Prop. 1 (Cov(T,u) chiếu lên contrast) chưa được kiểm thật: phép thử dấu đăng ký là suy biến; độ lớn chỉ tương quan 0,50 (bỏ Q4B 0,36) | Trung bình | V17-N7 |

**Kết luận chiến lược:** tier (β = 0, pooled row Fisher) là phương pháp lõi đã được kiểm chứng. Mọi lớp tinh chỉnh estimator/selector trên tier ở V16–V17 đều có lợi trung bình nhỏ (≤ 0,002 nats ở W3) và rủi ro thật. Đóng góp mạnh nhất ở 2 bit là **2-D (`tier_slim`)**, không phải estimator.

**Việc tiếp theo chủ dự án đã chọn (12/12):** chỉ làm **A0–A4** (so với baseline frontier). Xem §8. Đang chờ tài khoản. Toàn bộ tài khoản đã được bàn giao lại chủ dự án.

**Mọi hướng phát triển đã đề xuất** (A0–A6, B1–B5, việc CPU C1–C4, 12 thí nghiệm PDF chưa chạy, kèm trạng thái duyệt): §7–§8. **Dump lớn ngoài git** (`fisher_seqZ`, `dr_curves`, `fisher_alt`, ≈ 45 GB): 2 Kaggle dataset public, khôi phục bằng `experiments/ops_v17/fetch_v17_dumps.sh` (§9).

---

## 1. Định nghĩa và quy ước (bắt buộc giữ nguyên để so sánh được)

- **Sổ byte theo hàng:** `row_bits_cost(b, c, g) = b·c + ceil(c/g)·(16 + b)`, với c = số cột và g = nhóm lượng tử. Phụ phí cố định Σ(32c + 20r) tính chung cho mọi phương pháp. So sánh luôn ở **cùng byte**. Với baseline có bpw thực khác (SliM 2,32 so với 2,29 ở W2g64), dùng `budget_bpw` (V13 deviation 1).
- **Tier group** luôn 128. Fisher và E chỉ phụ thuộc (model, calib seed), không phụ thuộc ô W2/W3.
- **Ô chuẩn:** W3g128 (≈ 3 bit, nhóm 128) và W2g64 (≈ 2 bit, nhóm 64). Bỏ W2g128 (chế độ sụp, TQ-N3) và 4 bit (không có lợi, TQ-N2).
- **Họ estimator Fisher:** f_β = Σ_s z_s / T_s^β, với z_s là Fisher của chuỗi s và T_s = năng lượng gradient chuỗi s (u_s = z_s / T_s).
  - Gồm b0 (= tier, pooled), b25, b50, b75, b100 (= seqnorm V16) và mom8 (median-of-means 8 khối).
  - Một lượt backward cho ra mọi β. β = 1 trùng bit với seqnorm V16 (`test_v17.py`).
- **Tách dữ liệu V17** (đóng băng, `PROTOCOL_V17_W1.md` §3):
  - **fit:** 128 chuỗi C4-train theo seed. **fit-heldout:** seed 1000 + s.
  - **A** = C4-val window [0, 128) để chọn. **B** = C4-val window [128, n) để xác nhận. n = 256, riêng Llama n = 252 (QL-A66).
  - WikiText-2 test đã bị nhìn nhiều lần, chỉ dùng cho lịch sử.
  - **final** = C4-val doc ≥ 2000, **chưa chạm**, dành cho E23.
- **Thống kê:** chênh lệch cặp per-window; bootstrap theo cụm 8 window liền nhau, B = 10000; p một phía có hiệu chỉnh +1; Holm trong từng thí nghiệm. Seed là bản lặp calibration.
- **Tên model ngắn:**
  - Q4B = Qwen3-4B-Base, Q17B = Qwen3-1.7B, Q25 = Qwen2.5-3B
  - L8 = Llama-3-8B, L32 = Llama-3.2-3B, L31 = Llama-3.1-8B
  - M7 = Mistral-7B-v0.3, Q7 = Qwen2.5-7B

---

## 2. Lịch sử V10–V16 (đã xác lập trước V17)

Chi tiết: `positive_findings/tier_quant_V10_V14.md`, `positive_findings/tier_quant_V15.md`, `positive_findings/tier_quant_V16.md`; `negative_findings/tier_quant_V10_V14.md`, `negative_findings/tier_quant_V15.md` (gồm cả V16-N1…N5). Handoff cũ: `HANDOFF.md` (V10–V14), `HANDOFF_V16.md`, `REPORT_V15_V16.md`.

**Dương (giữ):**
- **TQ-P1/P2, H-70B, H-70B-ZS, V15-P6:** tier thắng GPTQ cùng byte ở 2–3 bit, kể cả Llama-3-70B (4/4 cặp; zero-shot +2,70 điểm).
- **V11-C2, V11-C1, V12-H8, H-13B, H-SEED8B:** thắng trên Qwen2.5-3B, Phi-3.5, Llama-3-8B, Llama-2-13B, gộp 3 seed.
- **V12-HZ:** lợi PPL chuyển thành zero-shot 7/8 ô.
- **Trực giao với nền khác:**
  - H-ORTH-ROT: tier cộng thêm trên rotation 5/5.
  - H-ORTH-RTN: tier_rtnq thắng AWQ-RTN 5/5.
  - H-ORTH-AWQ: thắng 5/6 trên nền AWQ-GPTQ.
- **H-2D / H-2D-b:** `tier_slim` thắng SliM-LLM 4/4 ô. Ví dụ Llama-3-8B W2g64 PPL 50,53 → 20,25, Qwen2.5-3B W2g64 27,40 → 18,18.
- **H-SPEED:** kernel bit trộn ngang uniform ở M = 1 (RTX 1,005–1,013). Fp16 → tier nhanh 1,6–2,5×.
- **Lý thuyết:**
  - T1: thứ hạng ΔL khớp ½ Σ f_r E_r.
  - T2: bộ phân bổ tối ưu chứng minh được cho proxy.
  - T3: proxy rời rạc dự đoán thứ hạng lợi giữa job.
- **Chi phí và kỹ thuật:**
  - TQ-X3: chi phí GPTQ không đổi, phụ phí D-R + Fisher 1,5–3 phút.
  - TQ-X4 / V15-P5: offload engine trùng bit, chạy 70B trên 1 GPU.
- **V15:**
  - V15-P2: Fisher theo hàng mang thông tin thật.
  - V15-P3: tier thắng 4 quy tắc phân bổ khác cùng backend.
  - V15-P4: tập bit {3,4,5,6} thắng ở W4.
  - V15-P8: vách flip giữa 2,5–3 bit.
- **V16:**
  - V16-P1/P3: lỗi Qwen3 do lệch miền Fisher; calib cùng miền thì tier thắng mọi ô.
  - **V16-P5/P6:** seqnorm trên C4 sửa Qwen3 mà không hại.
  - V16-P4: MoM cứu zero-shot.

**Âm (giữ để không lặp):**
- TQ-N1/QL-C4/SMOL-*: SmolLM2 thua. Nguyên nhân là act-order cố định trong khi baseline là best-of.
- TQ-N2: không có lợi ở 4 bit. TQ-N3: W2g128 là chế độ sụp. TQ-N4: dùng MSE thay Fisher thì sụp; phân bổ theo lớp kém phân bổ theo hàng.
- **H-SLIM:** tier đơn thua SliM ở Qwen2.5-3B W2g64 (+0,319). 2-D sửa được.
- **H-SPEED (−):** ở M ≥ 8, tier chậm hơn uniform 6–18%. Cần kernel GEMM tensor core.
- T1 (−): xấp xỉ hàng độc lập sai về độ lớn (cross-row 0,32). T3 (−): dạng đóng log(AM/GM) không dự đoán được.
- **V15-N1/N4, V16-N1..N5:**
  - Qwen3 W3 tier thua khi Fisher lệch miền; tính cộng tính gãy ở Q4B s0.
  - Loại token sink hại.
  - Định hình Fisher (f^α, co rút, winsorize) không tổng quát.
  - Seqnorm không luôn tốt ở W2. MoM/true_seqnorm hỏng ở L32 W3 s0.
- **Các hướng ngoài tier:**
  - V10-FORQ (null): chọn calibration theo Fisher không hơn ngẫu nhiên.
  - V10-KV / MP-N1: noise shaping KV hại.
  - V10-CNRG: tương tác cặp dương có hệ thống.

---

## 3. V17: câu hỏi nghiên cứu, giả thuyết và suy luận

Kế hoạch gốc: `handoff/V17/Quantization_AI_V17_NeurIPS_Research_Breakthrough.pdf` (40 ý tưởng I01–I40 trong `ideas.csv`, 24 thí nghiệm E01–E24 trong `experiments.csv`, 6 method M1–M6). Pipeline: `PIPELINE_V17.md`. Protocol đóng băng trước khi chạy: `PROTOCOL_V17_W1.md`, `PROTOCOL_V17_W2.md`, `PROTOCOL_V17_W3.md`.

**Câu hỏi gốc:** vì sao estimator Fisher pooled (tier) đôi khi chọn sai phương án (Qwen3-4B s0), và vì sao seqnorm, thứ sửa được lỗi đó, lại hại ở W2 (L8 W2 s0 +0,19 nats)? Có quy tắc "decision-aware" nào chọn đúng estimator theo từng ô không?

**Mô hình lý thuyết (PDF):**
- **Prop. 1:** chênh giữa pooled và seqnorm xấp xỉ Cov(T, u) chiếu lên contrast của quyết định. Một vài chuỗi năng lượng lớn kéo hướng Fisher pooled.
- **Prop. 2:** cái quan trọng là sai số chiếu lên contrast giữa các phương án, không phải sai số Fisher toàn cục.
- **Thống kê Δ_dec** = J_f0(a_seqnorm) / J_f0(a_tier), tính chỉ từ dữ liệu fit, là ứng viên "decision law".

**Giả thuyết đã đăng ký và kết quả:**

| ID | Giả thuyết | Kết quả |
|---|---|---|
| P1 | Không β cố định nào đạt cả hai gate E03 | **Xác nhận** (V17-A2) |
| P2 | Bộ chọn trên A đạt cả hai gate | **Xác nhận ở W1** (V17-A2); **trượt** trên họ mới (V17-N6) |
| P3 | L8 W2: Δ_dec < 1,1 nhưng chênh NLL thật giữa β > 0,05 (proxy không trung thực) | **Xác nhận** (V17-N1, V17-A2: b25 +0,07, b50 +0,21) |
| P4 | Q4B s0: Δ_dec > 2, β tối ưu ≥ 0,75 | **Xác nhận** (Δ_dec 2,85/2,91; chọn b100) |
| H-E02 | Δ_dec dự báo "pooled thua seqnorm" tốt hơn ESS và top-1% row mass | **Đạt theo chữ** (Q4B ρ 0,95, Q25 0,93), nhưng **không tổng quát**: L8 −0,29, M7 −0,54 (V17-A10) |
| H-E02b | Cov(T,u) chiếu lên contrast dự báo dấu chênh NLL trên A ở ≥ 80% ô | **Đạt theo chữ (6/6) nhưng suy biến**: proj > 0 ở 24/24 ô do tối ưu; độ lớn Spearman 0,50, bỏ Q4B còn 0,36 (V17-N7) |
| H-E04 | Bỏ chuỗi T lớn dịch phương án về seqnorm; bỏ ngẫu nhiên thì không | **Xác nhận ở Q4B** (V17-A3); **ngược ở L8 W2** (V17-N2) |
| H-E10 | Một estimator bền đạt cả hai gate trên ≥ 2 họ mà không cần chọn | **Bác bỏ** → kill (V17-N4) |
| H-E11 | Phần dư finite-bit ở W2 lớn hơn W3 và giải thích V17-N1 | **Xác nhận trên 2 họ** (V17-A4: trung vị 0,120 so với 0,006) |
| E05 | Tăng n calibration có giải quyết lỗi không? | Seqnorm không mất lợi khi tăng n; pooled n = 32 mới hại (V17-A6) |
| E08 | Miền calib so với β | Khớp miền quan trọng hơn β (0,01–0,02 nats) (V17-A7) |
| E09 | Ngân sách bit; gate PDF "dự báo regret tốt hơn Spearman ≥ 15% trên 2 họ held-out" | Mô tả: lợi/hại của β co về 0 khi ngân sách rộng; MoM8 duy nhất không thua (V17-A8). **Gate không tính được như đăng ký** (chỉ Q4B/L8 s0, không dump λ); thiết kế thay thế: §7.3 C2 |
| H-E12 | FAR (đo NLL thật) thắng dswap ≥ 1,15× và thắng a0 ở ≥ 3/6 ô | **Bác bỏ** → kill (V17-N5) |
| E18 Gate C | Bộ chọn đóng băng không thua tier > +0,002 ở mọi ô họ mới; DARQ-K2 giữ ≥ 80% | **Bác bỏ** (V17-N6); kèm dương V17-A9 |
| Gate B (PDF/W1/W3) | Thủ tục phức tạp (DARQ/CIR, FAR) phải thắng bộ chọn đơn giản trên A | **Không đạt:** DARQ-K2 giữ 84% lợi ở W1 nhưng không thắng bộ chọn (V17-A5), chỉ 68% ở E18 (V17-N6); FAR ≈ 0 trong khi bộ chọn trên A lấy +0,26/+0,36 ở L8 s1/Q4B s0 (V17-N5) |
| E06 | Estimator có số hạng chéo theo chuỗi tốt hơn proxy f·E | **Bác bỏ tổng quát:** chỉ đúng Qwen3-0.6B (V17-A1, V17-N3 cập nhật) |

**Chuỗi suy luận chính của V17:**
1. A0 (CPU): ở các ô tier hỏng, proxy pooled xếp hạng **ngược** NLL thật (Spearman −0,74). Δ_dec lớn ⇔ seqnorm cứu được. → Δ_dec là ứng viên decision law.
2. Nhưng ở L8 W2, Δ_dec ≈ 1 mà seqnorm vẫn thua 0,19 → lỗi không nằm ở estimator (V17-N1, P3).
3. E11 tách bằng nội suy W(α): với α ≤ 0,5, seqnorm đúng là tốt hơn như proxy bậc hai dự báo. Thua +0,19 chỉ xuất hiện khi α → 1 → **tương tác finite-bit** giữa các hàng 2 bit (V17-A4). Ở W3 phần dư nhỏ hơn ~20–34×.
4. Hệ quả: ở W3, proxy bậc hai đủ dùng, chỉ cần chọn estimator. Ở W2, mọi quy tắc chỉ dựa proxy đều mù → phải đo NLL thật (bộ chọn trên A, FAR).
5. E04/E10: cơ chế "vài chuỗi năng lượng lớn" đúng ở Q4B (V17-A3) nhưng ngược ở L8 W2. Đối chứng bỏ ngẫu nhiên cũng đổi NLL 0,075 → độ nhạy finite-bit lấn át → không estimator cố định nào an toàn (V17-N4).
6. Bộ chọn trên A (đo thật, 6 ứng viên) đạt ở W1 (thua tối đa +0,0006) → phương pháp đề xuất W3 (V17-A2). DARQ lọc rẻ (V17-A5).
7. FAR (đo thật ở mức khối hàng) thắng trên tập fit nhưng mất khi re-GPTQ và chấm trên B → tìm kiếm cục bộ overfit / không tính bù lỗi GPTQ lan sang hàng sau (V17-N5).
8. E18 (holdout họ mới, quy tắc đóng băng): bộ chọn có 1 ô thua có ý nghĩa (+0,0024), lợi trung bình W3 chỉ −0,0015 → **không đạt**. Còn tier so với GPTQ: 18/18 thắng (V17-A9).
9. Kiểm lại hai giả thuyết cơ chế trên toàn bộ ô (CPU, 12/12):
   - **H-E02:** Δ_dec chỉ dự báo tốt ở Qwen, nơi có chuỗi năng lượng lớn (khớp bước 1 và V17-A3). Ở Llama và họ mới thì không, khớp bước 2–3 (lỗi W2 là finite-bit, proxy mù) (V17-A10).
   - **H-E02b:** phép thử dấu của Prop. 1 suy biến về mặt toán học. Nếu hai plan đều tối ưu cho objective của mình ở cùng byte, thì phép chiếu luôn ≥ 0, nên Prop. 1 chưa được kiểm. Độ lớn phép chiếu chỉ tương quan vừa phải với chênh NLL (V17-N7).
   - → Cơ chế "Cov(T,u)" mô tả đúng Q4B nhưng **không cho luật chọn tổng quát**. Điều này củng cố kết luận chiến lược: giữ tier làm lõi; tinh chỉnh estimator không đáng.

**Bài học phương pháp luận:**
- Lợi ích trên tập dùng để chọn/fit thường không sống sót trên tập xác nhận (FAR, bộ chọn trên họ mới).
- Mọi claim phải có split chọn/xác nhận tách biệt, gate đóng băng trước và kiểm định theo cụm.


### 3b. Trạng thái 6 method của PDF (M1–M6)

| Method | Nội dung (PDF §06) | Trạng thái V17 | ID |
|---|---|---|---|
| M1 DARQ | Chọn plan có upper regret thấp theo bootstrap document, xác nhận trên B | Chạy CPU (15 ô W1) + E18. Giữ 84% lợi ở W1 nhưng 68% ở E18; **không thắng bộ chọn đơn giản → kill theo gate PDF** | V17-A5, V17-N6 |
| M2 CIR | Fit w(T,u) bằng dự báo contrast held-out, co rút theo nhóm layer | **Chưa làm bản đầy đủ.** Mới chạy các estimator cố định gần nó (trimT90, clipT4med, dirmed…) và tất cả trượt gate. Bản fit w(T,u) chưa viết | V17-N4 |
| M3 FAR | Đo signed loss của swap hợp lệ cùng byte, chọn move theo finite difference, re-anchor ≤ 2 vòng | Đã chạy (E12) → **kill**. Sai lệch: không re-anchor giữa vòng, không thêm interaction low-rank | V17-N5 |
| M4 SGR | Minimax regret theo kịch bản (domain, độ dài, bin năng lượng) | **Chưa làm** (E15). Gần nhất là UCB max_β của DARQ | – |
| M5 R2D | tier × SliM × group size hợp lệ, sổ byte đầy đủ + kernel | **Chưa làm trong V17.** Nền có sẵn: `tier_slim` V14 (H-2D thắng SliM 4/4), kernel H-SPEED | H-2D, H-SPEED |
| M6 PRESERVE | Phân bổ theo rủi ro hành vi (teacher KL, GSM8K) có guard NLL | **Chưa làm** (E16) | – |

### 3c. Trạng thái 40 ý tưởng (I01–I40, `handoff/V17/ideas.csv`)

Ký hiệu: ✔ đã kiểm (có kết luận), ◐ làm một phần, ✘ chưa làm.

| ID | Ý tưởng | TT | Kết quả / chỗ tìm |
|---|---|---|---|
| I01 | Hiệp phương sai năng lượng–hướng Cov(T,u) | ◐ | A0 (V17-A0); H-E02 (V17-A10); H-E02b suy biến (V17-N7); cần phép thử độ lớn đăng ký trước (§7.3 C1) |
| I02 | Tách nguồn đuôi (sink / non-sink theo vị trí) | ✘ | E07 chưa chạy; liên quan V15-N2, V16-N1 (loại sink hại) |
| I03 | Tín hiệu hiếm hay nhiễm bẩn | ✔ | E04 drop/dup: đúng ở Q4B, ngược ở L8 W2 (V17-A3, V17-N2) |
| I04 | Scaling cỡ mẫu lồng nhau | ✔ | E05 (V17-A6) |
| I05 | Họ lũy thừa β + chọn trên A | ✔ | E03 (V17-A2), E18 (V17-N6) |
| I06 | Chuẩn hoá theo contrast (fit β trên phép chiếu swap) | ✘ | Phần lõi của M2 CIR, chưa làm |
| I07 | Cắt năng lượng có điều kiện | ◐ | Chỉ cắt không điều kiện (trimT90, clipT4med) → trượt (V17-N4); bản theo cụm hướng chưa làm |
| I08 | Trung vị theo hướng | ✔ | dirmed/coordmed trượt (V17-N4) |
| I09 | Đơn vị document so với chunk | ✘ | Chưa làm |
| I10 | ESS | ✔ | ESS thua Δ_dec trong dự báo ở Qwen; cả hai vô dụng ở Llama/họ mới (V17-A10) |
| I11 | Lệch target Fisher (nhãn thật / lấy mẫu / teacher) | ✔ | E06: nhãn thật ≈ lấy mẫu (Spearman 0,88) (V17-A1) |
| I12 | Số hạng chéo gradient token | ✔ | E06: không tổng quát (V17-N3) |
| I13 | Can thiệp sink | ✘ | E07 chưa chạy |
| I14 | Cơ chế chuẩn Q/K (Qwen3) | ✘ | Chưa làm |
| I15 | Chuyển Fisher xuyên miền | ◐ | E08 chỉ C4 ↔ WikiText (V17-A7); đa ngôn ngữ/code/toán chưa làm |
| I16 | Giai thừa Fisher × Hessian | ◐ | E08 (V17-A7); V16 `fis_alt` (QL-G-V16-1) |
| I17 | Thứ hạng gần biên quyết định | ◐ | E09 có dữ liệu; gate không tính được đúng như đăng ký (không có họ held-out, không dump λ); thiết kế thay thế ở §7.3 C2 |
| I18 | Đường ổn định plan theo ngân sách | ✔ | E09 mô tả (V17-A8) |
| I19 | Chứng chỉ khoảng cách solver | ✘ | Chưa làm (V14 T2: tối ưu cho proxy) |
| I20 | Bất định đường cong E_r(b) | ✘ | Chưa làm |
| I21 | Thang nhiễu hữu hạn α | ✔ | E11 (V17-A4) |
| I22 | Sửa bằng swap có dấu | ✔ | E12 FAR → kill (V17-N5) |
| I23 | Tương tác thưa giữa hàng | ✘ | Chưa làm (FAR không có low-rank interaction); V14 T1 (−): cross-row 0,32 |
| I24 | Trôi activation xuyên lớp (tính lại E sau lớp trên) | ✘ | Chưa làm; MixQuant làm hướng này |
| I25 | Tier hai chiều | ◐ | V14 H-2D (`tier_slim`); E13 sổ byte chính xác chưa chạy |
| I26 | β theo module, co rút phân cấp | ✘ | Chưa làm |
| I27 | Codebook không đều | ✘ | E14 chưa chạy; A4 sẽ so QuIP#/AQLM/QTIP |
| I28 | Bất biến với rotation | ✘ | Không làm trong V17; V13 H-ORTH-ROT (tier cộng thêm trên rotation) |
| I29 | Fallback có guard rủi ro | ✔ | Bộ chọn có tier dự phòng: tỉ lệ chọn tier 11% (W3) / 44% (W2), 1 chấp nhận sai (M7 W3 s0) (V17-N6) |
| I30 | Minimax regret theo kịch bản | ◐ | Chỉ UCB max_β của DARQ (V17-A5); M4 chưa làm |
| I31 | Contrast hành vi | ✘ | E16 chưa chạy |
| I32 | Flip theo margin | ✘ | V15-P8 (vách 2,5–3 bit); E17 chưa chạy |
| I33 | Hệ quả sinh dài | ✘ | Chưa làm (V10 SEA) |
| I34 | Rủi ro đa ngôn ngữ | ✘ | Chưa làm |
| I35 | MoE routing | ✘ | E22 chưa chạy |
| I36 | VLM | ✘ | E22 chưa chạy |
| I37 | Hồi sinh noise shaping KV | ✘ | Không làm; MP-N1 (âm) |
| I38 | Phân bổ theo kernel | ✘ | E20 chưa chạy; V14 H-SPEED |
| I39 | Biên chi phí calibration | ◐ | E05 (theo n), DARQ (số eval); chưa có frontier GPU-h |
| I40 | Luật chuyển checkpoint (họ mới, 70B) | ◐ | E18 họ mới (V17-A9, N6); 70B (E19) chưa chạy |

---

## 4. Kết quả V17 chi tiết (theo thí nghiệm)

Số liệu đầy đủ:
- `RESULTS_V17.md` (W1: E01, E03), `RESULTS_V17_W2.md` (W2: E04/E10, E11, E09, E08, E05; W3: E12, E18), tự sinh.
- `results_v17.json`, `results_v17_w2.json`, `results_v17_e12.json`, `results_v17_e18.json`; `experiments/analysis/v17/*.json`.
- Thư mục job: `experiments/results/v17-*` (131).

| Thí nghiệm | Job | Ô | Kết quả chính | ID |
|---|---|---|---|---|
| E01 parity | trong t/w2 | L8, Q25, Q4B | PPL và bitmap trùng V16 **bit-exact** → gate đạt | V17-A0b |
| A0 (CPU) | – | 14 ô V16 | Spearman proxy vs NLL −0,74 ở ô hỏng; Δ_dec 2,85 (Q4B s0) | V17-A0 |
| E03 β + bộ chọn | `v17-t-*` (15), `v17-w2-*` (9) | Q4B, Q17B, Q25, L8, L32 × W3/W2 × 3 seed | Bộ chọn − tier ≤ +0,0006; seqnorm tới +0,192 | V17-A2 |
| E04/E10 | `v17-c-*` (18) | Q4B, L8, Q25 × W2/W3 × 3 | drop4 −0,102 ở Q4B; L8 W2 ngược; không estimator cố định nào đạt | V17-A3, N2, N4 |
| E11 finite-bit | `v17-e11-*` (6) | L8 s0, Q4B s0/s1 × W2/W3 | Phần dư W2 0,197/0,120/0,053; W3 ≤ 0,025 | V17-A4 |
| E05 n calib | `v17-e05-*` (10) | Q4B, L8 W3 × 5 seed | b100 không tệ hơn ở 40 ô; b0 n = 32 tệ hơn 3/5 seed L8 | V17-A6 |
| E06 ngữ nghĩa estimator (CPU) | `v17-e06-*` (19) | 6 model nhỏ, RTN 3 bit | Chỉ Qwen3-0.6B: seqcoh −0,115 so với proxy; 5 model còn lại proxy tốt nhất hoặc ngang | V17-A1, N3 |
| E08 giai thừa miền | `v17-e08-*` (18) | Q4B, L8, Q25 × 3 | Khớp miền lấy 0,01–0,02; b100 không thua trong cùng miền | V17-A7 |
| E09 ngân sách | `v17-e09-*` (12) | Q4B, L8 s0, 6 ngân sách | Ngân sách chật: Q4B lợi lớn, L8 W2 hại lớn; MoM8 an toàn | V17-A8 |
| DARQ (CPU) | – | 15 ô W3 | K2: 84% lợi oracle, 40% eval; không thắng bộ chọn | V17-A5 |
| H-E02 (CPU) | – | 75 ô E03/E05/E08/E09/E11/E18 | Δ_dec Spearman 0,58 / AUC 0,71 toàn bộ (1/ESS 0,37, top-1 0,35); theo họ bảng dưới | V17-A10 |
| H-E02b (CPU) | – | 24 ô W3 có dump u_s | Đúng dấu 6/6 ô lớn nhưng proj > 0 ở 24/24 (suy biến); Spearman độ lớn 0,50 (held-out 0,51; bỏ Q4B 0,36) | V17-N7 |
| E12 FAR | `v17-far-*` (6) | L8, Q4B W2g64 × 3 | far −0,004; dswap −0,023/−0,041; 1/6 ô có ý nghĩa | V17-N5 |
| E18 họ mới | `v17-h-*` (18) | M7, Q7, L31 × W3/W2 × 3 | Bộ chọn: W3 −0,0015, W2 −0,022, ô tệ nhất +0,0024 (có ý nghĩa); DARQ-K2 68%; tier > GPTQ 18/18 | V17-N6, A9 |

**H-E02 theo họ** (Spearman giữa chỉ báo và g = NLL_A(tier) − NLL_A(seqnorm); `experiments/results_v17_e02.json`):

| Họ | n ô | seqnorm tốt hơn | Δ_dec | 1/ESS | top-1 mass |
|---|---|---|---|---|---|
| Q4B | 22 | 20 | **0,95** | 0,68 | 0,68 |
| Q25 | 9 | 6 | **0,93** | 0,26 | 0,26 |
| L8 | 20 | 8 | −0,29 | −0,24 | −0,24 |
| M7 | 6 | 3 | **−0,54** | 0,24 | 0,24 |
| L31 | 6 | 3 | 0,03 | −0,36 | −0,36 |
| Q7 | 6 | 4 | 0,03 | −0,24 | −0,24 |
| L32, Q17B | 3 mỗi họ | – | ±0,5 (n quá nhỏ) | | |

**H-E02b theo ô** (`experiments/analysis/v17/e02b_cpu.json`; chênh = NLL_A(tier) − NLL_A(seqnorm); proj_rel = Σ c_r·ΔD_r / J(tier)):
- Ô có |chênh| > 0,005 (6 ô): Q4B s0 (+0,109; proj 0,47), Q4B s1 (+0,015; 0,17), L32 s1 (+0,016; 0,051), L32 s2 (+0,009; 0,045), L8 s2 (+0,005; 0,035), L31 s2 (+0,009; 0,020). Tất cả tier thua, tất cả proj > 0.
- 18 ô còn lại: |chênh| ≤ 0,004, proj 0,005–0,064, vẫn luôn dương.

**E06 tổng hợp cuối (19 job; NLL ứng viên − proxy f·E, âm = tốt hơn):**

| Model | n seed | tokdiag | seqcoh | seqcoh_true | Số seed thắng proxy (tok/seq/seq_true) |
|---|---|---|---|---|---|
| Qwen3-0.6B | 5 | −0,079 | **−0,115** | −0,101 | 5/5/5 |
| Llama-3.2-1B | 3 | −0,003 | +0,035 | +0,013 | 1/0/1 |
| Qwen2.5-0.5B | 3 | +0,004 | +0,014 | +0,005 | 1/0/1 |
| Qwen2.5-1.5B | 2 | +0,012 | +0,040 | +0,022 | 0/0/0 |
| Qwen3-1.7B | 3 | +0,012 | +0,020 | +0,018 | 0/0/1 |
| SmolLM2-360M | 3 | +0,016 | +0,021 | +0,019 | 0/0/0 |

**E18 từng ô** (bộ chọn trên A − tier, trên B, nats; p sau Holm; lựa chọn của DARQ-K2):

| Ô | chọn | chọn − tier | p_Holm | DARQ-K2 |
|---|---|---|---|---|
| l31-w2-s0 | tier | 0 | 1 | – |
| l31-w2-s1 | mom8 | **−0,1853** | 1 | – |
| l31-w2-s2 | tier | 0 | 1 | – |
| l31-w3-s0 | b50 | +0,0003 | 1 | b25 +0,0037 |
| l31-w3-s1 | b25 | −0,0071 | 1 | b25 −0,0071 |
| l31-w3-s2 | b100 | −0,0082 | 1 | b25 −0,0086 |
| m7-w2-s0 | mom8 | −0,0027 | 1 | – |
| m7-w2-s1 | mom8 | −0,0032 | 1 | – |
| m7-w2-s2 | b75 | +0,0020 | 1 | – |
| m7-w3-s0 | b25 | **+0,0024** | **0,005** | b25 +0,0024 |
| m7-w3-s1 | tier | 0 | 1 | tier 0 |
| m7-w3-s2 | b50 | −0,0006 | 1 | tier 0 |
| q7-w2-s0 | tier | 0 | 1 | – |
| q7-w2-s1 | b50 | −0,0090 | 1 | – |
| q7-w2-s2 | tier | 0 | 1 | – |
| q7-w3-s0 | b100 | −0,0007 | 1 | tier 0 |
| q7-w3-s1 | b50 | +0,0006 | 1 | b25 +0,0010 |
| q7-w3-s2 | b75 | +0,0002 | 1 | b25 −0,0002 |

**E12 từng ô** (lợi trên B so với tier, dương = tốt; p_Holm của FAR; bộ chọn A trong job):

| Ô | far | dswap_prox | dswap_rand | p | bộ chọn A |
|---|---|---|---|---|---|
| l8 s0 | −0,010 | −0,186 | −0,022 | 1,0 | tier (0) |
| l8 s1 | +0,024 | +0,050 | −0,187 | 0,50 | mom8 (+0,258) |
| l8 s2 | −0,032 | +0,002 | −0,033 | 1,0 | tier (0) |
| q4b s0 | −0,022 | −0,001 | +0,009 | 1,0 | mom8 (+0,359) |
| q4b s1 | −0,013 | −0,023 | −0,019 | 1,0 | b50 (+0,032) |
| q4b s2 | +0,028 | +0,024 | +0,007 | **0,001** | b25 (+0,021) |

Fit-gain (tập 32 window, âm = cải thiện): far −0,005…−0,036, dswap −0,012…−0,089 → không chuyển sang B.

**Sai lệch E12 so với PDF (ghi trong `PROTOCOL_V17_W3.md`):** không re-anchor giữa các vòng (0 lượt GPTQ trung gian), không thêm interaction low-rank, không so CASA/CoopQ/MixQuant. Mỗi thủ tục dùng 64 query; khối hàng ≈ 1e-4 ngân sách. Plan cuối được GPTQ lại toàn bộ rồi mới chấm.

---

## 5. Hướng đã đóng (không mở lại nếu không có lý do mới)

| Hướng | Lý do đóng | ID |
|---|---|---|
| Estimator Fisher cố định thay tier (trimT90, clipT4med, dirmed, coordmed, trimmean10, drop/dup) | Mỗi cái đều có ô thua 0,12–0,25 | V17-N4 |
| FAR / dswap (tìm kiếm cục bộ khối hàng bằng NLL thật) | Không sống sót qua re-GPTQ + held-out | V17-N5 |
| Bộ chọn β trên A làm phương pháp chính | Gate C trượt, lợi W3 rất nhỏ | V17-N6 |
| DARQ thay bộ chọn đầy đủ | Giữ 68% < 80% | V17-N6 |
| Estimator có số hạng chéo theo chuỗi (seqcoh/tokdiag) | Chỉ 1/6 model | V17-N3 |
| Δ_dec làm "decision law" chọn estimator theo ô | Ngược dấu ở L8/M7, vô dụng ở L31/Q7 | V17-A10 |
| Phép thử **dấu** của Prop. 1 | Suy biến (luôn dương do tối ưu). Muốn giữ Prop. 1 thì đăng ký phép thử độ lớn trên ô mới (§7.3 C1) | V17-N7 |
| Định hình Fisher, loại sink, tập bit rộng, tỉa hàng | V16 | V16-N1..N3 |
| Noise shaping KV, chọn calib theo Fisher | V10 | MP-N1, V10-FORQ |

---

## 6. Đánh giá novelty và vị thế (12/12/2026)

Đã tìm trên web (nguồn ở cuối mục). Chưa thấy paper trùng đúng cả gói "Fisher theo hàng × đường cong lỗi GPTQ đo thật × knapsack {2,3,4} cùng byte". Nhưng từng phần đều đã có:

| Paper | Trùng | Ghi chú |
|---|---|---|
| MixLLM (arXiv 2412.14590) | **Rất cao** | Mixed precision giữa output features, độ quan trọng toàn cục, báo thắng SliM-LLM |
| CMPQ (2410.13056) | Cao | Precision theo kênh 2–4 bit, dùng activation norm thay Fisher |
| SliM-LLM (2405.14917) | Cao | Mixed precision theo nhóm theo salience; repo đã có baseline và `tier_slim` thắng nó (H-2D) |
| MixQuant (2607.23047), GAMMA (2605.18475) | Trung bình | Knapsack/Lagrange theo lớp, nền GPTQ/AWQ |
| Fisher-guided closed-form (2611.35589), FAMPWQ (2608.24945) | Trung bình | Fisher × lỗi theo lớp |
| HAWQ (pre-LLM) | Gốc ý tưởng | Hessian + quy hoạch nguyên theo lớp |

**Đính chính đánh giá đưa chủ dự án trong chat 12/12:**
- Chat nói "mới chỉ so với GPTQ". Điều này **không đúng với toàn repo**: V13–V14 đã so SliM-LLM (H-SLIM/H-2D), AWQ và rotation (H-ORTH-*), có kernel (H-SPEED) và 70B (H-70B).
- Phần còn thiếu thật sự là: MixLLM, CMPQ, QuIP#/AQLM/QTIP, đường cong theo số bit, và zero-shot trên họ mới.

**Ước lượng chủ quan khả năng nhận** (chưa tính H-2D/70B/kernel đã có, nên thực tế có thể cao hơn một chút):

| Nơi nộp | Hiện tại | Nếu làm thêm A0–A4 |
|---|---|---|
| NeurIPS/ICML/ICLR | 5–10% | 20–30% |
| AAAI/IJCAI | 10–15% | 25–35% |
| Hạng A (AISTATS, ECAI…) | 20–30% | 40–50% |
| Workshop efficient ML | 50–70% | 70–80% |

**Điểm khác biệt có thể bảo vệ:**
1. E_r(b) đo thật bằng GPTQ theo hàng.
2. **2-D tier × SliM** thắng SliM ở 2 bit.
3. Kernel M = 1 ngang uniform.
4. Quy trình held-out chặt với nhiều kết quả âm có gate đóng băng.
5. Cơ chế finite-bit (V17-A4) giải thích vì sao proxy bậc hai hỏng ở 2 bit.

Nguồn: [MixLLM](https://arxiv.org/pdf/2412.14590), [SliM-LLM](https://arxiv.org/html/2405.14917v2), [CMPQ](https://arxiv.org/pdf/2410.13056), [MixQuant](https://arxiv.org/pdf/2607.23047), [GAMMA](https://arxiv.org/pdf/2605.18475), [Fisher-guided closed-form](https://arxiv.org/pdf/2611.35589), [FAMPWQ](https://arxiv.org/pdf/2608.24945), [Elastic Precision](https://arxiv.org/pdf/2611.00915), [ScaleBITS](https://arxiv.org/html/2602.17698v1), [Survey mixed precision LM](https://arxiv.org/pdf/2510.16805), [Layer bit-width allocation](https://arxiv.org/pdf/2608.28003).

---

## 7. Hướng phát triển và việc tiếp theo (nguồn duy nhất; trước đây ở `DIRECTIONS_V17.md`)

Mọi hướng đã đề xuất trong phiên V17 (chat với chủ dự án 12/12/2026), kèm trạng thái duyệt. Không có gì trong mục này đã được code hay chạy, trừ khi ghi "XONG".

### 7.0 Trạng thái duyệt (đọc trước)

| Nhóm | Trạng thái | Ghi chú |
|---|---|---|
| **A0–A4** (so trực tiếp với baseline mạnh) | **Chủ dự án ĐÃ CHỌN (12/12)**, chờ đồng ý lần cuối và cấp 6 tài khoản RTX | §8 |
| A5 (70B), A6 (tốc độ) | Chủ dự án **không chọn** | Giữ lại để tham khảo, §8 |
| B1–B5 (bài báo "đánh giá chặt và kết quả âm") | Chủ dự án **không chọn** | Phương án dự phòng nếu gate A thua, §7.2 |
| Việc CPU còn mở trong V17 (C1–C4) | Không cần Kaggle; C1 **XONG** 12/12; C2–C4 chưa làm | §7.3 |
| Thí nghiệm PDF chưa chạy (E07, E13–E17, E19–E24) | Chưa duyệt | §7.4 |

**Quy tắc:** mọi hướng ngoài A0–A4 là **đổi hướng nghiên cứu**, nên phải hỏi chủ dự án trước (CLAUDE.md §1).

### 7.2 Phần B — Bài báo "đánh giá chặt chẽ và kết quả âm" (không chọn, giữ làm dự phòng)

**Luận điểm:**
- Phần lớn lợi ích của các bước tinh chỉnh mixed-precision không còn khi chấm trên dữ liệu chưa thấy.
- Cách chia bit theo hàng đơn giản là đủ.
- Bằng chứng: chuỗi kết quả âm có gate đóng băng của V17: V17-N3, N4, N5, N6, cộng V17-N7 mới.

| Mã | Nội dung | Kaggle | GPU-h |
|---|---|---|---|
| B1 | Tổng hợp kết quả âm V15–V17 thành bảng "lợi trên tập chọn so với tập chấm": bộ chọn β (V17-N6), FAR (V17-N5), estimator bền (V17-N4), cross-term theo chuỗi (V17-N3) | Không | 0 |
| B2 | Kiểm tra quá khớp của chính baseline: SliM-LLM và MixLLM cũng tìm kiếm trên calib. Đo khoảng cách A↔B ngay trong dữ liệu A1 | Dùng lại A1 | 0 |
| B3 | Dao động theo seed: thêm 2 seed × 5 phương pháp × 1 model × 2 mức bit. So độ lệch giữa seed với mức "cải thiện" các paper báo | 20 job | ~16 |
| B4 | Chấm cuối trên tập final (C4-val doc ≥ 2000, chưa từng dùng; = E23), **một lần duy nhất**, với quy tắc đã đóng băng | 24 job | ~8 |
| B5 | Viết bản nháp paper: phương pháp, quy trình, bảng, related work (MixLLM, SliM-LLM, CMPQ, MixQuant, GAMMA, HAWQ…) | Không | 0 |

B1 có thể làm trên CPU ngay, không cần tài khoản.

### 7.3 Việc còn mở trong V17, làm được trên CPU (không cần Kaggle)

#### C1 — H-E02 và H-E02b: **XONG 12/12/2026**
- **H-E02** → V17-A10 (`experiments/qlab/analyze_v17_e02.py`).
  - Đạt theo chữ nhờ Q4B và Q25.
  - Không tổng quát: L8 −0,29, M7 −0,54.
- **H-E02b** → V17-N7 (`experiments/analysis/v17/e02b_cpu.py` → `e02b_cpu.json`).
  - Đạt theo chữ: 6/6 ô có |chênh| > 0,005.
  - Nhưng phép thử **suy biến**: phép chiếu luôn dương, 24/24 ô.
  - Chỉ phần độ lớn mang thông tin (Spearman 0,50).
- **Hướng tiếp nếu muốn giữ Prop. 1:** đăng ký lại phép thử dạng độ lớn **trước** khi có dữ liệu mới, rồi kiểm trên các ô A1/A2:
  - Spearman giữa proj_rel và chênh NLL trên A ≥ 0,5;
  - đạt ở ≥ 2 họ held-out.
  - Cần dump `fisher_seqZ` cho các ô đó. Dump hiện có đã lưu public, xem §7.5.

#### C2 — Gate E09 ("cải thiện dự báo regret ≥ 15% trên 2 họ held-out"): **chưa tính, và không tính được đúng như đăng ký**
- **Vì sao:**
  - E09 chỉ chạy Q4B và L8, 1 seed (12 job `v17-e09-*`). Không có họ held-out nào.
  - Job không dump biên Lagrange (λ) theo ma trận, nên không dựng được bộ dự báo "boundary".
- **Đề xuất (cần đăng ký trước khi tính):**
  1. regret_A(a) = NLL_A(a) − min_a' NLL_A(a') trên các ứng viên (b25, b50, b75, b100, mom8) ở mỗi ngân sách.
  2. Bộ dự báo 1, "Spearman": 1 − Spearman(f_β, f_0) toàn cục.
  3. Bộ dự báo 2, "boundary": khối lượng Fisher của các hàng đổi bit giữa a và tier, Σ_r f0_r·|E_r(b_a) − E_r(b_tier)|. Tính được từ `alloc_*.pt` và `dr_curves.pt` có sẵn.
  4. Gate: bộ dự báo 2 có sai số dự báo regret (MAE trên thứ hạng) nhỏ hơn bộ 1 ≥ 15% ở cả Q4B và L8. Ghi rõ đây là **trong mẫu**, không phải held-out.
  5. Muốn held-out thật thì chạy thêm E09 trên M7/Q7: 2 họ × 6 ngân sách, khoảng 12 job T4. Việc này cần duyệt.

#### C3 — Bộ chọn có biên an toàn (đề xuất từ V17-N6)
- **Quy tắc:** giữ tier; chỉ đổi sang phương án β khác khi lợi trên A vượt biên δ, với δ là ngưỡng thống kê, ví dụ cận dưới bootstrap > 0.
- **Ước lượng hồi cứu** δ trên dữ liệu W1/W2, rồi thử trên E18 như holdout giả.
- E18 đã bị nhìn, nên muốn claim thì cần ô mới: có thể ghép vào A2 với 4 model.
- Đây là đổi hướng nhỏ, cần chủ dự án duyệt.

#### C4 — B1 (tổng hợp kết quả âm)
Làm được ngay trên CPU, không phụ thuộc A.

### 7.4 Thí nghiệm trong PDF V17 chưa chạy (`handoff/V17/experiments.csv`)

| ID | Nội dung | Ô | Gate (PDF) | Ghi chú ưu tiên |
|---|---|---|---|---|
| E07 | Cơ chế sink: nhiễu BOS/prefix, mặt nạ vị trí | Q4B, Q17, Q25, L8; ctx 512/2048 | Hiệu ứng đi qua hướng T, không qua khối lượng sink thô; nếu không thì rút claim | Thấp: V17-N6 cho thấy cơ chế không giúp chọn trên họ mới |
| E13 | 2-D đúng byte (SliM chính thức, `tier_slim`, R2D, GPTQ; export hợp lệ) | Q25, L8, Q4B W2/W3 × 3 seed | Thắng ở cùng packed bpw, chênh ≤ 0,01, hoặc chỉ Pareto | **Cao**: gần A2; nên gộp vào A2 |
| E14 | Quantizer khác: AWQ, rot, SqueezeLLM, OmniQuant | L8, Q4B W3 × 3 seed | Kiểm FP và offload trùng trước; không gọi bản "-like" là chính thức | Trung bình |
| E15 | Regret theo kịch bản: C4, code, toán, tiếng Việt; average/DRO/TASA | L8, Q4B, M7 W3 | NLL miền tệ nhất lợi ≥ 0,02, trung bình giảm ≤ 0,01 | Trung bình: hợp với C3 |
| E16 | Giữ lập luận: GSM8K, TASA/FragCal/DPQ | Q4B-instruct, L8-instruct W3 × 3 seed | ≥ 2 điểm % so với phương pháp mạnh nhất, hoặc không kém mà tiết kiệm bộ nhớ đáng kể | Trung bình: V16 có lỗ GSM8K của Qwen3 |
| E17 | "Vách" theo bit rate | Q4B, L8, Q25; 2,2–4,2 bpw | Không claim chuyển pha nếu luật dự báo held-out không thắng đường fit trơn | Thấp, nhưng trùng một phần A3 |
| E19 | Xác minh 70B (tier, seqnorm, DARQ) | Llama-3-70B W3 × 3 seed | Byte packed trùng; lợi ổn định so với tier và baseline mạnh | = A5, chủ dự án không chọn |
| E20 | Kernel native: reload packed, batch 1/8 | Q4B/L8 W3 | P50/P95, bộ nhớ, throughput; không claim tốc độ cho lượng tử giả lập | = A6, không chọn |
| E21 | Baseline frontier: AQLM, QuIP#, GPTVQ, SqueezeLLM, SliM | L8, Q4B W2/W3 | Báo riêng phần không khả thi; không giả parity | ≈ A1 + A4 (đã chọn) |
| E22 | Mở phạm vi: MoE, VLM, KV | Một model nhỏ mỗi loại, chỉ sau khi duyệt phạm vi | Không có tín hiệu thì kill; không phải lõi bài | Thấp |
| E23 | Xác nhận khoá trên tập final | Họ/miền held-out, 5 seed các ô ưu tiên | Holm, không kém, effect size, đúng byte; không tune thêm | **Bắt buộc trước khi nộp** (= B4) |
| E24 | Tái lập và phát hành | Một môi trường độc lập + checkpoint packed | Mọi claim chính truy về kết quả thô; nếu không thì hoãn nộp | **Bắt buộc trước khi nộp** |

**Thứ tự đề xuất sau A0–A4:**
1. Gộp E13 vào A2.
2. Làm C2 và C3 trên CPU.
3. Chạy E23 (= B4) một lần trên tập final.
4. E24.
5. Các thí nghiệm còn lại chỉ làm khi chủ dự án duyệt.

### 7.5 Dữ liệu lớn ngoài git (đã xử lý 12/12, theo yêu cầu chủ dự án: lưu PUBLIC)

- **Dump lớn KHÔNG nằm trong git, đã lưu lên 2 Kaggle dataset PUBLIC (12/12/2026)** (QL-A74): `qlab-v17-fisher-seqz` (72 file `fisher_seqZ__*.pt`, ≈ 25 GB, 24 ô W3) và `qlab-v17-curves-fisher-alt` (230 file `dr_curves.pt` + `fisher_alt.pt` của mọi job V17, ≈ 20 GB). Tài khoản nào cũng tải được. Khôi phục về đúng chỗ: `REPO=$PWD bash experiments/ops_v17/fetch_v17_dumps.sh` (tìm dataset theo slug bằng `kaggle datasets list -s <slug>`; tên chủ dataset không ghi trong repo, QL-A55). Trong kernel Kaggle: thêm dataset làm input, đường dẫn `/kaggle/input/<slug>/`; `MANIFEST.csv` ánh xạ tên file → `experiments/results/...`.
- Hai loại dump này cần cho C1 mở rộng, C2 (E09 thay thế: cần `dr_curves.pt` + `alloc_*.pt`; `fisher_alt.pt` cho Spearman f_β), DARQ, và mọi phân tích Prop. 1–3.
- Job mới (A0–A4, …) phải tự lưu dump lớn theo cách này **ngay khi tải kết quả về**, không đợi cuối đợt.
- Quyết định còn treo (chi tiết §9): force-push xoá `fisher_alt.pt` V16 lớn và một tên tài khoản thật khỏi lịch sử git; 3 bản sao model public trên Kaggle (giấy phép Llama).
- **Đã xác minh 12/12:** `qlab-v17-fisher-seqz` 72/72 file và `qlab-v17-curves-fisher-alt` 230/230 file, kích thước khớp `MANIFEST.csv`; một tài khoản khác tìm và đọc được (public); script khôi phục chạy thử thật cho mỗi dataset, file tải về trùng từng byte với bản gốc (QL-A75 về lỗi 499 khi tạo).

(Phần A — A0–A6 — ở §8.)

---

## 8. Kế hoạch tiếp theo chủ dự án ĐÃ CHỌN: A0–A4 (chưa code, chưa chạy)

Chủ dự án chọn **A0–A4**, bỏ A5 (70B), A6 (tốc độ) và toàn bộ phần B. Cần chủ dự án đồng ý lần cuối và cấp tài khoản. A5, A6 ở cuối mục này; B1–B5 ở §7.2 (đề xuất, không chọn, giữ làm dự phòng).

**Phạm vi chung:**
- **Model:** Llama-3-8B (L8), Llama-3.1-8B (L31), Mistral-7B-v0.3 (M7), Qwen2.5-7B (Q7). A0 thêm Llama-2-7B.
- **Ô:** W3g128 và W2g64; 3 seed.
- **Cùng bpw thực** cho mọi phương pháp, tính cả scale, zero-point, bảng tra và codebook.
- **Đo:** NLL C4 trên tập B; PPL WikiText2; zero-shot ARC-e/c, HellaSwag, PIQA, WinoGrande (tái dùng bộ chấm trùng lm-eval của V13-VAL).

| Mã | Nội dung | Job | GPU-h | Trạng thái |
|---|---|---|---|---|
| **A0** | Tái lập SliM-LLM, MixLLM, CMPQ trên Llama-2-7B, so số paper. Gate: lệch ≤ 5% PPL, nếu không đạt thì không dùng bản tự viết làm baseline | 6 | ~6 | Đã chọn |
| **A1** | SliM-LLM, MixLLM, CMPQ × 4 model × 2 ô × 3 seed | 72 | ~80 | Đã chọn |
| **A2** | GPTQ, tier **và `tier_slim`** chạy lại với đủ bộ đo mới (kết quả cũ chỉ có NLL C4) | 24 | ~24 | Đã chọn |
| **A3** | Đường cong theo bpw {2,0; 2,5; 3,0; 4,25} × 5 phương pháp × 2 model × 1 seed | 40 | ~32 | Đã chọn |
| **A4** | QuIP#, AQLM, QTIP 2 bit: đo **checkpoint công bố** bằng quy trình của mình, không tự lượng tử | ~8 | ~5 | Đã chọn |
| A5 | Llama-3-70B: tier, GPTQ, SliM-LLM, 2 mức bit, 1 seed; dùng engine offload 70B từ V15 | 4 | ~32 | Không chọn |
| A6 | Đo tốc độ: gom hàng cùng bit thành 3 ma trận con, chạy kernel có sẵn | 2–3 | ~5 | Không chọn |

(Tổng A0–A4: ~150 job, ~147 GPU-h, cộng 15% dự phòng ≈ 170 GPU-h.)

**Gate đóng băng đề xuất:** tier (hoặc `tier_slim`) "thắng" nếu thoả cả hai điều kiện:
- trung bình không kém baseline tốt nhất quá 0,005 nats trên B;
- tốt hơn ở ≥ 50% ô.

Nếu không đạt thì ghi âm.

**Điều chỉnh sau khi rà lại repo (nên áp dụng):**
- **SliM-LLM đã có trong `jobs.py`** (`"slim" in want`, `slim_ref_alloc`, `tier_slim.py`, `test_tier_slim.py`). A1 phần SliM chỉ cần cấu hình, không viết mới. A0 cho SliM có thể dùng kết quả V13 làm đối chứng.
- **Nên đưa `tier_slim` (2-D) vào A2.** Đây là phương pháp mạnh nhất của mình ở 2 bit (H-2D), nên so với MixLLM bằng nó, không chỉ bằng tier đơn.
- **Cần viết mới:**
  - MixLLM: có thể không có code công bố; tự viết lại phần chọn bit toàn cục theo output feature.
  - CMPQ: kênh theo activation norm.
  - Cách tính bpw thống nhất cho codebook (AQLM) và Hadamard (QuIP#/QTIP).
  - Bộ đo zero-shot offline. Đã có bộ chấm trùng lm-eval từ V13 (VAL), tái dùng.
- **Rủi ro:**
  - Kernel QuIP#/AQLM/QTIP có thể không chạy trên RTX Pro 6000 (Blackwell, sm_120). Khi đó giải nén sang fp16 để đo.
  - Hàng đợi T4/CPU Kaggle kẹt (QL-A70): stage model và checkpoint **ngay đầu**, qua CPU.

**Tài khoản và thời gian:**
- Cần **đúng 6 tài khoản RTX**: ~170 GPU-h; mỗi tài khoản ~30 h/tuần (reset thứ Bảy 00:00 UTC); 2 GPU song song mỗi tài khoản.
- Yêu cầu cho mỗi tài khoản: đã xác minh SĐT (kernel internet), đã chấp nhận luật cuộc thi RTX (QL-A62) và điều khoản Llama.
- Tài khoản thứ 7 chỉ rút ngắn khoảng 2 giờ.
- Thời gian: ~24–30 giờ kể từ khi đồng ý.
  - Stage 3–6 giờ, song song với code 6–8 giờ.
  - A0 + pilot 2 giờ.
  - Chạy chính ~14 giờ trên 12 GPU.
  - Phân tích 2–3 giờ.

**Lý do chọn A (từ phiên 12/12):** reviewer sẽ đòi so với MixLLM, SliM-LLM, CMPQ, và ở 2 bit thì cả QuIP#, AQLM, QTIP. Repo đã có so sánh SliM-LLM (H-SLIM, H-2D: `tier_slim` thắng 4/4), AWQ, rotation, kernel (H-SPEED) và 70B (H-70B) từ V13–V14. Phần còn thiếu thật sự là MixLLM, CMPQ, nhóm codebook/Hadamard ở 2 bit, đường cong theo bpw, và zero-shot trên các họ mới (QL-A71).

**Nếu gate A thua:** ghi kết quả âm; bài báo chuyển hẳn sang Phần B (§7.2), tier làm baseline đơn giản.

**A5, A6** (trong bảng trên): đã đề xuất, chủ dự án **không chọn**; giữ để tham khảo (E19 = A5, E20 = A6 trong §7.4).
- **Nếu làm cả A5 và A6:** cần 8 tài khoản, ~230 GPU-h, 30–40 giờ.

---

## 9. Vận hành: những gì cần biết để chạy tiếp

**Code:**
- `experiments/qlab/`:
  - `jobs.py`: job_wq, mọi biến thể, FAR, SliM.
  - `qlab.py`: Fisher, `fisher_extra_estimators`, agg = "multi".
  - `make_plan_v17.py` → `plan_v17.json`.
  - `orchestrate.py`: điều phối Kaggle.
  - `release.py`: đóng gói release, có hash.
  - `stage_v15.py`: stage asset.
  - `analyze_v17*.py`.
  - `test_v17.py`: smoke, gồm `w3_far` chứng minh các hàng GPTQ độc lập khi cho trước H.
- CPU: `experiments/analysis/v17/` (`a0_proxy_vs_actual.py`, `darq_cpu.py`, `e02b_cpu.py`, `ptload.py`, `v17lib.py`).
- Cách chạy: `experiments/README.md`. Quy tắc Kaggle: `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`.
- Phân tích cũ (`analyze_v17*.py`, `darq_cpu.py`) cần torch. Python hệ thống của container không có torch, và `download.pytorch.org` bị proxy chặn. Nếu đĩa đủ chỗ thì `pip install --no-cache-dir torch`; nếu không, đọc `.pt` bằng `experiments/analysis/v17/ptload.py` (numpy, QL-G-V17-7) như `e02b_cpu.py`.
- **Dump lớn KHÔNG nằm trong git, đã lưu lên 2 Kaggle dataset PUBLIC (12/12/2026)** (QL-A74): `qlab-v17-fisher-seqz` (72 file `fisher_seqZ__*.pt`, ≈ 25 GB, 24 ô W3) và `qlab-v17-curves-fisher-alt` (230 file `dr_curves.pt` + `fisher_alt.pt` của mọi job V17, ≈ 20 GB). Tài khoản nào cũng tải được. Khôi phục về đúng chỗ: `REPO=$PWD bash experiments/ops_v17/fetch_v17_dumps.sh` (tìm dataset theo slug bằng `kaggle datasets list -s <slug>`; tên chủ dataset không ghi trong repo, QL-A55). **Đã xác minh 12/12:** `qlab-v17-fisher-seqz` 72/72 file và `qlab-v17-curves-fisher-alt` 230/230 file, kích thước khớp `MANIFEST.csv`; một tài khoản khác tìm và đọc được (public); script khôi phục chạy thử thật cho mỗi dataset, file tải về trùng từng byte với bản gốc. Trong kernel Kaggle: thêm dataset làm input, đường dẫn `/kaggle/input/<slug>/`; `MANIFEST.csv` ánh xạ tên file → `experiments/results/...`. Kiểm còn file nào chỉ ở local: `git status --ignored --short experiments/results | head`.
- Bảng trạng thái 131 job của orchestrator (ẩn danh, không tên tài khoản): `experiments/ops_v17/state_v17_anon.json`.

**Script vận hành:** bản làm sạch (không token, không tên thật, đường dẫn qua biến môi trường) đã lưu ở **`experiments/ops_v17/`** (xem README ở đó). Bản gốc trong scratchpad sẽ mất. Tóm tắt:
- `start_v17.sh`: chạy `orchestrate.py` với `QLAB_WORK`, danh sách tài khoản từ biến môi trường, `keep_users`.
- `commit_results.sh`:
  - ẩn danh tên tài khoản thành `accNN` (QL-A55, A68);
  - chỉ commit thư mục có `orchestrator_meta.json` và không có `.kaggle-partial` (QL-A69);
  - quét `KGAT_`/`hf_`/tên thật **chặn** commit.
- `watch.sh`:
  - chờ sự kiện COMPLETE/NEEDS_FIX/FAILED mới trong `orch.out`, gom theo đợt (đợi 10 phút yên);
  - theo dõi kernel stage theo cặp `user/slug`;
  - kiểm ≥ 5 phút một lần để tránh 429.
- `experiments/ops_v17/stage_ready.py`: ghi `model_kernels` vào `assets.json` với `public_refs = owner/slug`, `public_ready = True`.

**Stage model mới:**
- RTX offline, nên model phải là **public model kernel**.
- Kernel staging cần internet, nên chạy trên **CPU** (T4 có thể kẹt hàng giờ, QL-A70).
- Slug có thể đổi tên (`-c`): job tìm model qua `qlab_assets_manifest.json`, không qua slug.
- Kernel T4 đang QUEUED vẫn chiếm slot GPU: xoá khi không cần.

**Bảo mật:**
- Token Kaggle **không bao giờ** ghi vào file, repo hay memory. Repo public.
- Tên tài khoản thật ẩn danh trong repo.
- Email chủ dự án là riêng tư.

**Tài khoản:**
- **Đã bàn giao toàn bộ cho chủ dự án** (12/12/2026). Phiên này không còn giữ token nào; các bản sao trong scratchpad đã xoá.
- Sau bàn giao, theo yêu cầu chủ dự án, dùng **một lần** token của tài khoản đang giữ 2 kernel `qlab-m-mistral7b-v03-c`/`qlab-m-qwen25-7b-c` (token chỉ qua biến môi trường, không ghi file) để tạo 2 dataset public `qlab-v17-fisher-seqz` (≈ 25 GB, `fisher_seqZ__*.pt`) và `qlab-v17-curves-fisher-alt` (≈ 20 GB, `dr_curves.pt` + `fisher_alt.pt` mọi job V17). Không phải tài khoản dataset dùng chung trong quy tắc §6 (`acc66`), vì phiên này không giữ tài khoản đó. **Khi dọn tài khoản này, không xoá 2 dataset.**
- Không còn job nào chạy; lịch kiểm tra mỗi giờ `trig_015VDn4VbCjn2kwx9sBhDpQj` đã tắt.
- Có một tài khoản chủ dự án yêu cầu không dùng nữa (tên không ghi vào repo public; hỏi chủ dự án).

**Rủi ro còn lại trên Kaggle (cần chủ dự án xử lý vì đã bàn giao tài khoản):**
- Các bản copy model **public** do V17 stage vẫn còn trên 2 tài khoản đã bàn giao: `qlab-m-mistral7b-v03-c`, `qlab-m-qwen25-7b-c` (cùng một tài khoản) và `qlab-m-llama31-8b-c` (tài khoản khác). Tên tài khoản không ghi vào repo; tra bằng `kaggle kernels list --mine` trên từng tài khoản.
- Llama-3.1 có giấy phép hạn chế: QL-A21 yêu cầu giữ bản copy Llama ở chế độ private. V17 public hoá theo tiền lệ L8 để RTX offline đọc được.
- Nên chuyển các kernel đó sang private hoặc xoá khi không cần nữa (xoá là quyết định của chủ dự án). Riêng 2 dataset dump V17 thì **giữ public** (chủ dự án quyết 12/12; chỉ chứa thống kê Fisher/lỗi, không chứa trọng số model).

**Câu hỏi treo:** có force-push xoá các file lớn `fisher_alt.pt` và một tên tài khoản thật bị lộ (xem QL-A55) khỏi lịch sử git không (QL-A55, QL-A64)? Cần chủ dự án quyết; chưa làm.

---

## 10. Kinh nghiệm vận hành mới trong V17 (chi tiết theo ID)

| ID | Tóm tắt | Quy tắc |
|---|---|---|
| QL-A55, QL-A68 | Tên tài khoản thật lọt vào file public; race ghi meta sau khi ẩn danh | Ẩn danh trước commit, quét phải **chặn** |
| QL-A56 | "Sửa một chỗ, quên chỗ tương tự" | Sửa lỗi thì grep mọi chỗ cùng mẫu |
| QL-A57 | Container khởi động lại giết orchestrator | Có lịch dự phòng mỗi giờ tự khởi động lại |
| QL-A58 | Thiếu asset per-layer, lỗi lặp ở job anh em | NEEDS_FIX giữ job anh em |
| QL-A59 | PUSHFAIL "Maximum batch GPU session count of 2" | Đếm slot theo Kaggle, không theo state cục bộ |
| QL-A60 | `sleep` tiền cảnh bị chặn | Chờ bằng watcher nền + thông báo |
| QL-A61 | Thêm job khi orchestrator chạy release cũ | Build release mới rồi khởi động lại |
| QL-A62 | Tài khoản chưa chấp nhận luật cuộc thi RTX | Kiểm trước khi giao job |
| QL-A63 | Tag GPTQ không có `_at_` | Parser tag phải xử lý baseline |
| QL-A64 | `fisher_alt.pt` 53–100+ MB | Không dump mọi estimator; giới hạn kích thước |
| QL-A65 | E06 CPU OOM vì cache fp32 | Cache fp16 / theo lớp |
| QL-A66 | Llama chỉ 252 window C4 | Không lọc `len >= 256` |
| QL-A67 | Job T4 ×2 chia `w0/`, `w1/` | Script phân tích đọc cả thư mục con |
| QL-A69 | Commit lúc đang tải → file dở | Chỉ commit thư mục có meta, không có partial |
| QL-A70 | Hàng đợi T4/CPU kẹt hàng giờ; kernel T4 QUEUED chiếm slot GPU | Stage sớm, qua CPU; xoá T4 QUEUED khi đã có asset |
| QL-A72, QL-A73 | Trả tài khoản tách CPU/GPU lộn xộn; trả chậm, thiếu token | Quy tắc vận hành §8: giữ đúng số cần, trả nguyên tài khoản ngay kèm tên + token |
| QL-A71 | Đánh giá novelty mà chưa rà findings cũ (bỏ sót SliM/2-D/kernel/70B) | Grep findings và code trước khi đánh giá hay lập kế hoạch |
| QL-A76 | Mục kinh nghiệm nối cuối file rơi vào nhóm HMM; số đếm nhóm sai | Chèn trước nhóm "Kế thừa"; kiểm cả Tổng lẫn số đếm từng nhóm |
| QL-A75 | `datasets create` báo 499 nhưng dataset vẫn tạo; liệt kê file cắt ở 200 | Kiểm `list --mine` + so MANIFEST có phân trang trước khi tải lại; kiểm public bằng tài khoản khác |
| QL-A74 | Dump lớn bị gitignore chỉ nằm trong container; handoff ghi như luôn có sẵn và sai đường dẫn | Ghi rõ file chỉ có ở local; phân tích ngay khi dump còn; kiểm đường dẫn bằng `test -e` |

**Cách làm hay đã chứng minh trong V17** (QL-G-V17-1 tách A/B + gate đóng băng, QL-G-V17-2 một lượt backward cho cả họ estimator, QL-G-V17-3 nội suy W(α), QL-G-V17-4 stage model qua kernel CPU, QL-G-V17-5 watcher nền + lịch dự phòng, QL-G-V17-6 handoff theo phiên bản, QL-G-V17-7 đọc `.pt` không cần torch; chi tiết trong `experience_good/`):
- Một lượt backward cho mọi β/estimator, kiểm trùng bit bằng test.
- Gộp E01 vào cùng job với E02/E03.
- Gate đóng băng trước khi chạy, ghi cả kết quả âm.
- Commit kết quả theo đợt có quét bảo mật.
- Watcher gom sự kiện để giảm số lượt.

---

## Phụ lục A. Danh mục ĐẦY ĐỦ findings dòng tier V10–V17 (sinh tự động từ tiêu đề `### ` của các file finding, 12/12/2026)

Mỗi dòng = một mục, tra chi tiết bằng `grep -rn "<ID>" positive_findings negative_findings`. Tiêu đề được rút gọn ở 160 ký tự.

### Kết quả dương
- **`positive_findings/tier_quant_V10_V14.md`** (39 mục):
  - TQ-P1 — tier thắng GPTQ ở cùng byte trong dải 2–3 bit, trên nhiều họ mô hình
  - TQ-P2 — Lợi thế không giảm khi lên 70B; ở W3 còn lớn hơn ở 13B
  - V10-WQ — Pilot V10: tier thắng best-GPTQ ở 2–3 bit trên Qwen3-1.7B (7/7) và Qwen3-4B (5 thắng, 2 hòa)
  - V10-CNRG — (phần dương) Tổn hại lượng tử giữa các block phần lớn cộng tính; block cuối chi phối
  - V10-FORQ — (phần dương) Calibration cùng miền tăng mạnh độ chính xác GSM8K
  - TQ-X1 — Điểm rẽ nhánh đầu tiên sau lượng tử rơi vào token entropy cao
  - V10-KV — (phần dương) Key nhạy hơn value nhiều; K per-channel (kiểu KIVI) tốt nhất; sai số K tăng theo vị trí
  - V11-C2 — HOLDS: trung vị ΔNLL gộp < 0 trên 18 ô xác nhận
  - V11-C1 — (phần dương) Qwen2.5-3B và Phi-3.5 đạt C1: 5/6 ô thắng có ý nghĩa, 0 thua
  - V11-C4 — Metric phụ C4 cùng dấu với WikiText2 ở mọi ô W2/W3 của V11
  - V11-AUDIT — Không có bug làm đổi số; tái phân tích có tương quan giữ nguyên C1/C2; bất đối xứng sổ byte không đáng kể
  - V12-HZ — HOLDS: lợi thế PPL chuyển thành độ chính xác zero-shot (7/8 ô)
  - V12-H8 — (phần dương) Llama-3-8B: tier thắng lớn ở W2g64 và W3g128
  - H-ORTH-ROT — HOLDS: tier cộng thêm được trên nền rotation (5/5)
  - H-ORTH-RTN — HOLDS: tier_rtnq thắng AWQ-RTN (5/5; 13B W4 hòa)
  - H-ORTH-AWQ — (phần dương) tier trên nền AWQ-GPTQ thắng 5/6 ô
  - T4 — Độ phân tán Fisher đầu ra mà tier khai thác còn nguyên sau rotation và tăng sau AWQ
  - H-13B — HOLDS: Llama-2-13B tier thắng best GPTQ (2/2)
  - H-DET — HOLDS: Fisher tất định trùng từng bit
  - VAL — Tái lập được số công bố của Llama-3-8B (V13) và Llama-3-70B (VAL-70B, V14); bộ chấm zero-shot trùng lm-eval
  - H-70B — HOLDS: Llama-3-70B W3g128, tier thắng 4/4 cặp, 0 thua
  - H-70B-ZS — HOLDS: zero-shot 70B tier hơn GPTQ +2,70 điểm, thắng 6/6 tác vụ
  - H-SEED8B — HOLDS: Llama-3-8B, 3 seed gộp
  - H-2D — HOLDS: `tier_slim` (tier × SliM, 2-D) vượt SliM-LLM ở cả 4 ô
  - H-2D-b — (phần dương) `tier_slim` thắng tier đơn 4/4; ở W3g128 thắng dù dùng ít byte hơn
  - H-SPEED — (phần dương, sau khi khóa) Kernel bit trộn ngang uniform ở M = 1
  - T1 — (phần dương) Thứ hạng ΔL đo được khớp với ½ Σ f_r E_r
  - T2 — Bộ phân bổ tối ưu chứng minh được cho mục tiêu proxy của nó
  - T3 — (phần dương) Proxy rời rạc dự đoán được thứ hạng mức lợi giữa các job
  - H-A2 — (gián tiếp) Proxy phân bổ dự đoán được sai số
  - H-A3 — (phần dương) 2-D thu hẹp ≥ 30% khoảng cách tới FP16 so với GPTQ ở 2 bit
  - H-A5 — (phần dương) Ở 70B W3, tier không rotation thắng rotation + tier và rotation + GPTQ
  - V11-DEV1 — (thăm dò, phần dương) Trong cùng chế độ act-order, tier thắng gần như mọi ô; `tier_noact` thắng best-GPTQ 6/6 ô SmolLM2
  - V11-TG — (thăm dò, phần dương) Nhóm tier = nhóm lượng tử cho lợi lớn ở W2 với Llama và Qwen
  - SMOL-H4c — Nguyên nhân SmolLM2 thua: tier bị cố định act-order trong khi baseline là best-of {act, noact}
  - TQ-X2 — Mẫu phân bổ bit ở 70B rất ổn định giữa các nền: v_proj ~4 bit, q_proj ~2,2 bit
  - TQ-X3 — Chi phí tier chấp nhận được: thời gian GPTQ bằng GPTQ, phụ phí D-R + Fisher 1,5–3 phút ở 3B–8B
  - TQ-X4 — Offload engine và nạp theo lớp cho kết quả trùng từng bit, đủ chạy 70B trên một GPU
  - TQ-X5 — Baseline: AWQ giúp GPTQ rất mạnh ở Llama-3-8B W2g64; SliM thắng GPTQ lớn ở W2; rotation giúp GPTQ ở 8B/13B
- **`positive_findings/tier_quant_V15.md`** (8 mục):
  - V15-P1 — E00: pipeline tái lập chính xác số V12
  - V15-P2 — K1 và H-CTL đạt: Fisher theo hàng mang thông tin thật, rõ nhất ở 2 bit
  - V15-P3 — K2-a đạt: tier thắng 4 quy tắc phân bổ khác cùng backend, cùng byte
  - V15-P4 — H-BE2 (Llama-3-8B): tập bit dịch lên {3,4,5,6} thắng GPTQ ở W4
  - V15-P5 — E17: engine offload cho kết quả trùng tuyệt đối với chạy resident
  - V15-P6 — H-70B-S đạt (E02): tier thắng GPTQ ở Llama-3-70B seed 1 và 2
  - V15-P7 — E19 (H-AO): tier thắng best-GPTQ ở mọi ô W3 đã có
  - V15-P8 — E09: "vách" flip top-1 giữa 2,5 và 3 bit
- **`positive_findings/tier_quant_V16.md`** (7 mục):
  - V16-P1 — Lỗi của tier trên Qwen3 là do LỆCH MIỀN của Fisher, không do phương sai; Fisher từ WikiText-2 train sửa được
  - V16-P2 — AWQ làm base cứu tier trên Qwen3-4B-Base W3 (seed 0, là seed xấu)
  - V16-P3 — Công bằng (D24): khi MỌI phương pháp calib cùng miền (WikiText-2 train), tier thắng GPTQ ở mọi ô, kể cả Qwen3
  - V16-P4 — Zero-shot (D12/D25, Qwen3-4B-Base W3g128 seed 0, là seed xấu): median-of-means Fisher trên C4 cứu được tác vụ
  - V16-P5 — HEADLINE: Fisher chuẩn hoá theo chuỗi (seqnorm) trên C4, không cần dữ liệu cùng miền, sửa được Qwen3 và không làm hại mô hình khác
  - V16-P6 — Xác nhận seqnorm (wave 4): zero-shot 3 seed, GSM8K instruct, Llama-3-8B W3
  - V16-P7 — Llama-3.2-3B W3g128 (seed 0, T4 fp16): seqnorm tốt nhất
- **`positive_findings/tier_quant_V17.md`** (12 mục):
  - V17-A0 — Proxy pooled xếp hạng phương án NGƯỢC với NLL thật đúng ở các ô tier thất bại (CPU, 0 GPU-h, thăm dò)
  - V17-A0b — Các lần chạy lại V16 cùng cấu hình khớp bit-exact (tiền đề của E01)
  - V17-A1 — E06 (CPU, Qwen3-0.6B-Base, RTN 3 bit trung bình, g128): proxy f·E thua các cách tính có số hạng chéo
  - V17-A2 — E03 (W1, 19 ô): bộ chọn β trên A không bao giờ thua tier trên B quá +0,001 nats; seqnorm cố định thua tới +0,19
  - V17-A3 — E04 can thiệp xác nhận cơ chế "một vài chuỗi năng lượng lớn" (sơ bộ, 6/18 job c)
  - V17-A4 — E11: toàn bộ thất bại của seqnorm ở L8 W2 s0 (V17-N1) là phần finite-bit, không phải lỗi estimator
  - V17-A5 — DARQ trên CPU (15 ô W3, 5 họ): xếp hạng ứng viên bằng UCB proxy trên tập fit độc lập giảm chi phí eval mà giữ phần lớn lợi ích; không thắng bộ chọn …
  - V17-A6 — E05: lợi ích seqnorm (β = 1) không mất đi khi tăng số chuỗi calibration 32 → 2048; pooled (β = 0) cỡ nhỏ mới là thứ hại
  - V17-A7 — E08 (giai thừa calib × eval): khớp miền calibration quan trọng hơn β; trong cùng miền, β = 1 thường không thua
  - V17-A8 — E09 (ngân sách bit ±): lợi ích/thiệt hại của β lớn nhất ở ngân sách chật và co về 0 khi ngân sách rộng
  - V17-A9 — E18: phân bổ tier (row Fisher × E GPTQ, knapsack {2,3,4}) tổng quát sang 3 họ mới, không chỉnh gì
  - V17-A10 — H-E02: Δ_dec dự báo "seqnorm thắng tier trên A" tốt hơn ESS và top-1 mass; đạt gate đã đăng ký nhưng **không tổng quát sang họ mới**

### Kết quả âm / null
- **`negative_findings/tier_quant_V10_V14.md`** (35 mục):
  - TQ-N1 — SmolLM2-1.7B: tier thua best-GPTQ ở W2g64 (+0,51) và W3g64 (+0,008)
  - QL-C4 — GPTQ act-order hỏng trên SmolLM2: GPTQ W3g128 kém cả RTN
  - SMOL-H1 — Bị bác: SmolLM2 thua vì thiếu độ phân tán Fisher khai thác được
  - SMOL-H3-H4a-H4b-H5 — Bị bác: phân bổ bệnh lý, bug sổ byte g64, outlier trong hàng, đuôi cửa sổ
  - SMOL-H2 — Proxy theo lớp đoán sai dấu tác động của act-order so với end-to-end
  - TQ-N2 — Không có lợi ở 4 bit
  - TQ-N3 — W2g128 là chế độ sụp; thắng ở đây vô nghĩa và WikiText2/C4 ngược chiều
  - TQ-N4 — Trọng số MSE thay Fisher thì sụp; phân bổ theo lớp kém theo hàng; `kcal` không thắng ô nào
  - V11-C1 — (phần âm) Llama-3.2-3B không đạt C1: 2/6 ô thắng
  - V11-AUDIT — (phần âm) Với Student-t k = 3 seed, đa số ô mất ý nghĩa thống kê
  - V12-H8 — (phần âm) Llama-3-8B không đạt ≥ 3/4 ô; seed 0 phóng đại mức lợi
  - V12-HZ — (phần âm) Ngoại lệ zero-shot: Phi-3.5 W3g128 không cải thiện; Llama-3-8B W3 giảm trên ARC
  - TQ-X6 — PPL không phản ánh độ chính xác lập luận
  - H-ORTH-AWQ — (phần âm) Không đạt: thua ở Llama-2-13B AWQ W4
  - H-SLIM — Không đạt: tier đơn thua SliM-LLM ở Qwen2.5-3B W2g64
  - H-2D-b — (phần âm) Ở W2g64, so sánh tier_slim vs tier đơn chưa cùng byte; tier đơn ở byte của SliM vẫn thua SliM trên Qwen
  - TQ-N14 — Nhóm tier 64 không khả thi ở W2g64
  - H-SPEED — (phần âm) Lần đăng ký trước trượt ở W2g64; ở M ≥ 8 tier chậm hơn uniform
  - T1 — (phần âm) Xấp xỉ các hàng độc lập sai về độ lớn: cross-row 0,32 > 0,2
  - T3 — (phần âm) Dạng đóng liên tục log(AM/GM) không dự đoán được mức lợi
  - TQ-X7 — Proxy Fisher đường chéo + hàng độc lập thất bại trên smoke calibration nhỏ
  - H-A4 — Ngược giả thuyết: tier 0 bit không đóng góp phần lớn lợi ích
  - H-A3 — (phần âm) tier đơn không đạt ngưỡng thu hẹp 30% khoảng cách tới FP16
  - H-A5 — (phần âm) Ở Llama-3-8B W2g64, rotation + tier thắng tier không rotation
  - H-70B — (phần âm) Cặp AWQ-RTN ngược chiều trên C4 và có mức lợi nhỏ nhất
  - TQ-X8 — Ở 70B, AWQ và rotation không cộng thêm lợi cho tier
  - TQ-N15 — Fisher 70B sau AWQ lệch nhiều trên hàng q/k/gate (chưa giải thích)
  - TQ-N16 — GPTQ trên nền rotation ở 70B kém bất thường
  - TQ-X9 — Mô thức WikiText2 và C4 ngược chiều ở chế độ sụp hoặc trên nền AWQ
  - V11-DEV1 — (thăm dò, phần âm) Cố định no-act làm hỏng tier ở Llama-3.2-3B
  - V11-TG — (thăm dò, phần âm) Nhóm tier = nhóm lượng tử làm Phi-3.5 W2 sụp
  - V10-FORQ — NULL: chọn calibration theo Fisher-output không hơn ngẫu nhiên, margin hay on-policy
  - V10-KV — Âm: sigma-delta (noise shaping) cho KV làm K sụp, trên V không thắng per-token
  - V10-CNRG — (phần âm) Giả thuyết cộng tính chỉ đúng một phần: tương tác cặp có hệ thống và dương
  - MP-N1 — D-VNS: noise shaping cho V cache (TV-NS, từ V10-PROPOSAL) làm HẠI trên LLM thật
- **`negative_findings/tier_quant_V15.md`** (11 mục):
  - V15-N1 — Qwen3: tier thua GPTQ ở W3g128 (base và instruct); Fisher calibration lệch xa oracle
  - V15-N2 — H-K0 không đạt: tỉ trọng gradient token 0 của k/v phụ thuộc họ mô hình
  - V15-N3 — E07 lát cắt sớm: H-RS chưa có tín hiệu dương
  - V15-N4 — Tính cộng tính của proxy Fisher×E gãy ở Qwen3-4B-Base W3g128 seed 0
  - V16-N1 — Loại token sink khỏi Fisher (skip1/skip4) làm HẠI trên Qwen3
  - V16-N2 — Định hình Fisher (f^α, co rút, winsorize, chỉ dùng trung bình ma trận) và Fisher vòng kín không tổng quát
  - V16-N3 — Tập bit rộng hơn và cho tỉa hàng không sửa được seed xấu của Qwen3; SliM thắng tier ở seed đó
  - V16-N4 — seqnorm không phải lúc nào cũng tốt hơn tier ở W2 (2 bit, cực thấp)
  - V15-N5 — H-C1 không đạt theo tiêu chí chặt (E11), dù gần
  - V15-N6 — H-AW không đạt: AWQ chạy offload lệch PPL so với resident (E17)
  - V16-N5 — MoM và true_seqnorm hỏng trên Llama-3.2-3B W3 (seed 0)
- **`negative_findings/tier_quant_V17.md`** (7 mục):
  - V17-N1 — Lỗi của seqnorm trên Llama-3-8B W2 KHÔNG nhìn thấy được trong proxy pooled: không phải lỗi bộ ước lượng (CPU, thăm dò)
  - V17-N2 — E10: cắt năng lượng / estimator bền **không** đạt gate keep ở L8 W2 s0; ở L8 W2 cả can thiệp ngẫu nhiên cũng đổi NLL ~0,07 nats
  - V17-N3 — E06: lợi thế của estimator có số hạng chéo theo chuỗi (V17-A1) không tổng quát; 2/3 model ngược dấu
  - V17-N4 — E10 hoàn tất (18 ô, 3 họ, W2/W3): không estimator bền cố định nào thắng bộ chọn β trên A → dừng hướng "estimator cố định" (kill theo gate PDF)
  - V17-N5 — E12 FAR (đo thật, khối hàng ±1 bit) **không** đạt gate ở W2g64 (L8, Q4B × 3 seed) → kill FAR
  - V17-N6 — E18 Gate C (bộ chọn β trên A đóng băng, họ mới) **không đạt**; DARQ-K2 không đạt ngưỡng giữ lợi ích
  - V17-N7 — H-E02b (Prop. 1) "đạt" theo chữ nhưng là phép thử suy biến; chỉ phần độ lớn mang thông tin, và yếu

### Kinh nghiệm sinh ra trong V17 (QL-A55…A76, QL-G-V17-1…7)
- `experience_faults/experiences_CPU.md`: QL-A65 — E06 (job CPU) cache sai số RTN của mọi tier ở fp32 → OOM trên CPU Kaggle với Qwen3-1.7B
- `experience_faults/experiences_accounts.md`: QL-A55 — Tên tài khoản Kaggle thật lọt vào ~512 file public (kết quả/log V15–V16)
- `experience_faults/experiences_accounts.md`: QL-A62 — Tài khoản mới chưa chấp nhận luật cuộc thi cấp RTX → PUSHFAIL, chỉ còn T4
- `experience_faults/experiences_accounts.md`: QL-A68 — Tên thật lọt lại vì race: `orchestrator_meta.json` được ghi sau khi đã ẩn danh; bước quét chỉ cảnh báo, không chặn commit
- `experience_faults/experiences_accounts.md`: QL-A72 — Trả GPU nhưng giữ CPU của cùng tài khoản: chủ dự án phải gỡ rối ("lộn xộn")
- `experience_faults/experiences_accounts.md`: QL-A73 — Trả tài khoản thừa chậm và thiếu token
- `experience_faults/experiences_code.md`: QL-A63 — Tag GPTQ không có hậu tố `_at_`: tách tag theo `_at_` bỏ sót baseline
- `experience_faults/experiences_code.md`: QL-A67 — Job T4 ×2 chia biến thể ra `w0/`, `w1/`: script phân tích chỉ đọc thư mục gốc nên bỏ sót cả job
- `experience_faults/experiences_data.md`: QL-A74 — Dữ liệu phân tích lớn bị gitignore, chỉ nằm trong container, mà tài liệu chuyển giao ghi như thể luôn có sẵn
- `experience_faults/experiences_data.md`: QL-A64 — V17 `fisher_alt.pt` chứa 30 estimator → 53 MB (Q1.7B), vượt 100 MB với 8B: push GitHub sẽ bị chặn
- `experience_faults/experiences_data.md`: QL-A66 — Llama-3 chỉ cho 252 window C4 (không phải 256): bộ lọc `len >= 256` bỏ lặng lẽ cả 6 ô Llama-8B khỏi E03
- `experience_faults/experiences_kaggle_platform.md`: QL-A58 — Job offload 8B (E17) chết vì thiếu asset per-layer; cùng lỗi lặp ở 3 job anh em trước khi sửa
- `experience_faults/experiences_kaggle_platform.md`: QL-A59 — 25 lần PUSHFAIL "Maximum batch GPU session count of 2": orchestrator đếm slot lệch với Kaggle
- `experience_faults/experiences_kaggle_platform.md`: QL-A70 — Hàng đợi T4 và CPU của Kaggle kẹt QUEUED hàng giờ trên mọi tài khoản, trong khi RTX vẫn chạy
- `experience_faults/experiences_process.md`: QL-A56 — Lỗi tổng quát phiên V15–V16: "sửa một chỗ, quên chỗ tương tự" (bao trùm QL-A52–A55, A58–A60)
- `experience_faults/experiences_process.md`: QL-A57 — Container khởi động lại giết orchestrator và vòng auto-commit; slot trống, kết quả không commit
- `experience_faults/experiences_process.md`: QL-A60 — Dùng `sleep` tiền cảnh để chờ kết quả trong turn: bị chặn 4 lần, phí lượt
- `experience_faults/experiences_process.md`: QL-A61 — Thêm job vào plan trong lúc orchestrator đang chạy với release cũ → job loại mới lỗi CODE ngay
- `experience_faults/experiences_process.md`: QL-A69 — Commit lúc orchestrator đang tải kết quả: file `.kaggle-partial` và thư mục job dở dang lọt vào commit
- `experience_faults/experiences_research_method.md`: QL-A71 — Đánh giá novelty/vị thế cho chủ dự án mà chưa rà lại findings cũ trong repo
- `experience_good/experiences_code.md`: QL-G-V17-7 — Đọc file `torch.save` bằng numpy khi container không có torch
- `experience_good/experiences_kaggle_platform.md`: QL-G-V17-4 — Stage model cần internet qua kernel CPU, slug có thể đổi tên
- `experience_good/experiences_process.md`: QL-G-V17-6 — Tài liệu chuyển giao theo phiên bản, một file đầu vào
- `experience_good/experiences_research_method.md`: QL-G-V17-1 — Tách tập chọn (A) và tập xác nhận (B), gate đóng băng trước khi chạy, ghi cả kết quả âm
- `experience_good/experiences_research_method.md`: QL-G-V17-2 — Một lượt backward cho cả họ estimator, kèm test trùng bit với phiên bản cũ
- `experience_good/experiences_research_method.md`: QL-G-V17-3 — Nội suy W(α) = W_fp + α(W_q − W_fp) để tách phần bậc hai khỏi phần finite-bit
- `experience_good/experiences_threads.md`: QL-G-V17-5 — Watcher nền gom sự kiện theo đợt + lịch dự phòng mỗi giờ
- `experience_faults/experiences_kaggle_platform.md`: QL-A75 — `kaggle datasets create` báo `499 … CreateDataset` sau khi tải xong mọi file, nhưng dataset vẫn được tạo; liệt kê file bị cắt ở 200
- `experience_faults/experiences_process.md`: QL-A76 — Thêm mục kinh nghiệm bằng cách nối vào cuối file → mục dự án rơi vào nhóm "Kế thừa HMM-Develop", số đếm nhóm sai
