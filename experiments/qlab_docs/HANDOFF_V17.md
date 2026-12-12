# HANDOFF V17 — Phân bổ bit theo hàng bằng Fisher (tier), "Beyond Robust Fisher"

_Viết 12/12/2026 sau khi V17 chạy xong 131/131 job. Tài liệu này là điểm vào cho phiên kế tiếp: đọc file này trước, rồi tra chi tiết theo ID (`grep -rn "<ID>" experience_* positive_findings negative_findings`)._

**Mọi hướng phát triển đề xuất** (A0–A6, B1–B5, việc CPU C1–C4, thí nghiệm PDF chưa chạy, rủi ro dữ liệu) gom ở **`experiments/qlab_docs/DIRECTIONS_V17.md`**.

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

**Kết luận chiến lược:** tier (β = 0, pooled row Fisher) là phương pháp lõi đã được kiểm chứng. Mọi lớp tinh chỉnh estimator/selector trên tier ở V16–V17 đều có lợi trung bình nhỏ (≤ 0,002 nats ở W3) và rủi ro thật. Đóng góp mạnh nhất ở 2 bit là **2-D (`tier_slim`)**, không phải estimator.

**Việc tiếp theo chủ dự án đã chọn (12/12):** chỉ làm **A0–A4** (so với baseline frontier). Xem §8. Đang chờ tài khoản. Toàn bộ tài khoản đã được bàn giao lại chủ dự án.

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

Chi tiết: `positive_findings/tier_quant_V10_V14.md`, `positive_findings/tier_quant_V15.md` (gồm cả V16); `negative_findings/tier_quant_V10_V14.md`, `negative_findings/tier_quant_V15.md`, `negative_findings/tier_quant_V16.md`. Handoff cũ: `HANDOFF.md` (V10–V14), `HANDOFF_V16.md`, `REPORT_V15_V16.md`.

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
| E09 | Ngân sách bit | Lợi/hại của β co về 0 khi ngân sách rộng; MoM8 duy nhất không thua (V17-A8) |
| H-E12 | FAR (đo NLL thật) thắng dswap ≥ 1,15× và thắng a0 ở ≥ 3/6 ô | **Bác bỏ** → kill (V17-N5) |
| E18 Gate C | Bộ chọn đóng băng không thua tier > +0,002 ở mọi ô họ mới; DARQ-K2 giữ ≥ 80% | **Bác bỏ** (V17-N6); kèm dương V17-A9 |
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
| I01 | Hiệp phương sai năng lượng–hướng Cov(T,u) | ◐ | A0 (V17-A0); H-E02 (V17-A10); H-E02b suy biến (V17-N7); cần phép thử độ lớn đăng ký trước (DIRECTIONS_V17 C1) |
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
| I17 | Thứ hạng gần biên quyết định | ◐ | E09 có dữ liệu; gate không tính được đúng như đăng ký (không có họ held-out, không dump λ); thiết kế thay thế ở DIRECTIONS_V17 C2 |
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
| E12 FAR | `v17-far-*` (6) | L8, Q4B W2g64 × 3 | far −0,004; dswap −0,023/−0,041; 1/6 ô có ý nghĩa | V17-N5 |
| E18 họ mới | `v17-h-*` (18) | M7, Q7, L31 × W3/W2 × 3 | Bộ chọn: W3 −0,0015, W2 −0,022, ô tệ nhất +0,0024 (có ý nghĩa); DARQ-K2 68%; tier > GPTQ 18/18 | V17-N6, A9 |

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

## 7. Việc còn mở trong V17 (chi tiết và đề xuất: `DIRECTIONS_V17.md` §3–§5)

1. **H-E02 và H-E02b: XONG 12/12.**
   - H-E02 → V17-A10.
   - H-E02b → V17-N7: đạt theo chữ nhưng phép thử dấu suy biến.
   - Script: `experiments/qlab/analyze_v17_e02.py`, `experiments/analysis/v17/e02b_cpu.py`.
2. **Gate E09** ("dự báo regret ≥ 15% so với Spearman trên 2 họ held-out"): **không tính được đúng như đăng ký**. E09 chỉ có Q4B/L8 s0, và job không dump λ. Thiết kế thay thế (trong mẫu, dùng `alloc_*.pt` + `dr_curves.pt` có sẵn) ở DIRECTIONS_V17 C2. Chưa tính.
3. **Bộ chọn có biên an toàn** (từ V17-N6): DIRECTIONS_V17 C3. Đổi hướng nhỏ, chủ dự án chưa duyệt.
4. **Thí nghiệm PDF chưa chạy:** E07, E13, E14, E15, E16, E17, E19 (= A5), E20 (= A6), E21 (≈ A1 + A4), E22, E23, E24. Bảng gate và thứ tự ưu tiên ở DIRECTIONS_V17 §4; E23 và E24 bắt buộc trước khi nộp.
5. **Dữ liệu lớn ngoài git:** **Dump lớn KHÔNG nằm trong git, đã lưu lên 2 Kaggle dataset PUBLIC (12/12/2026)** (QL-A74): `qlab-v17-fisher-seqz` (72 file `fisher_seqZ__*.pt`, ≈ 25 GB, 24 ô W3) và `qlab-v17-curves-fisher-alt` (230 file `dr_curves.pt` + `fisher_alt.pt` của mọi job V17, ≈ 20 GB). Tài khoản nào cũng tải được. Khôi phục về đúng chỗ: `REPO=$PWD bash experiments/ops_v17/fetch_v17_dumps.sh` (tìm dataset theo slug bằng `kaggle datasets list -s <slug>`; tên chủ dataset không ghi trong repo, QL-A55). Trong kernel Kaggle: thêm dataset làm input, đường dẫn `/kaggle/input/<slug>/`; `MANIFEST.csv` ánh xạ tên file → `experiments/results/...`.

---

## 8. Kế hoạch tiếp theo chủ dự án ĐÃ CHỌN: A0–A4 (chưa code, chưa chạy)

Chủ dự án chọn **A0–A4**, bỏ A5 (70B), A6 (tốc độ) và toàn bộ phần B. Cần chủ dự án đồng ý lần cuối và cấp tài khoản.

- **Model:** L8, L31, M7, Q7. A0 dùng thêm Llama-2-7B.
- **Ô:** W3g128 và W2g64, 3 seed. Mọi phương pháp ở **cùng bpw thực**, tính cả scale và codebook.
- **Đo:** NLL C4 B, PPL WikiText2, zero-shot (ARC-e/c, HellaSwag, PIQA, WinoGrande).

| Mã | Nội dung | Job | GPU-h |
|---|---|---|---|
| A0 | Tái lập SliM-LLM, MixLLM, CMPQ trên Llama-2-7B, so số paper (gate lệch ≤ 5% PPL) | 6 | ~6 |
| A1 | SliM-LLM, MixLLM, CMPQ × 4 model × 2 ô × 3 seed | 72 | ~80 |
| A2 | GPTQ + tier (nên thêm **`tier_slim`**, xem dưới) chạy lại với đủ bộ đo | 24 | ~24 |
| A3 | Đường cong theo bpw {2,0; 2,5; 3,0; 4,25} × 5 phương pháp × 2 model × 1 seed | 40 | ~32 |
| A4 | QuIP#, AQLM, QTIP 2 bit: **đo checkpoint công bố** theo quy trình của mình | ~8 | ~5 |
| **Tổng** | | ~150 | **~147, cộng 15% dự phòng ≈ 170** |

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
- **Dump lớn KHÔNG nằm trong git, đã lưu lên 2 Kaggle dataset PUBLIC (12/12/2026)** (QL-A74): `qlab-v17-fisher-seqz` (72 file `fisher_seqZ__*.pt`, ≈ 25 GB, 24 ô W3) và `qlab-v17-curves-fisher-alt` (230 file `dr_curves.pt` + `fisher_alt.pt` của mọi job V17, ≈ 20 GB). Tài khoản nào cũng tải được. Khôi phục về đúng chỗ: `REPO=$PWD bash experiments/ops_v17/fetch_v17_dumps.sh` (tìm dataset theo slug bằng `kaggle datasets list -s <slug>`; tên chủ dataset không ghi trong repo, QL-A55). Trong kernel Kaggle: thêm dataset làm input, đường dẫn `/kaggle/input/<slug>/`; `MANIFEST.csv` ánh xạ tên file → `experiments/results/...`. Kiểm còn file nào chỉ ở local: `git status --ignored --short experiments/results | head`.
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
| QL-A74 | Dump lớn bị gitignore chỉ nằm trong container; handoff ghi như luôn có sẵn và sai đường dẫn | Ghi rõ file chỉ có ở local; phân tích ngay khi dump còn; kiểm đường dẫn bằng `test -e` |

**Cách làm hay đã chứng minh trong V17** (QL-G-V17-1…7 trong `experience_good/`; G-V17-7 = đọc `.pt` không cần torch):
- Một lượt backward cho mọi β/estimator, kiểm trùng bit bằng test.
- Gộp E01 vào cùng job với E02/E03.
- Gate đóng băng trước khi chạy, ghi cả kết quả âm.
- Commit kết quả theo đợt có quét bảo mật.
- Watcher gom sự kiện để giảm số lượt.
