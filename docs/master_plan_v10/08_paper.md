# Phần VIII. Phát triển bài báo NeurIPS

## VIII.1 Hai khung bài (chọn sau cổng K2/K5)

**Khung A — Hybrid (mặc định).**

- Tên làm việc: *"Bits Follow Output Curvature: Kronecker-Factored Bit Allocation and the Two Regimes of LLM Quantization Damage."*
- Phương án khác: *"Where Should the Bits Go? A Curvature–Margin Theory of Mixed-Precision LLM Quantization."*

**Khung B — Discovery (dự phòng 1).**

- Tên làm việc: *"Crossing the Margin: Why Low-Bit LLMs Fail at Decisions That Second-Order Proxies Cannot See."*

## VIII.2 Bản nháp abstract (Khung A)

> Mọi số trong ngoặc vuông là **chỗ trống chờ kết quả**. Số không có ngoặc là [VSF] đã có. Không được điền số trước khi có kết quả.

*Post-training quantization allocates bits as if all weights mattered equally, or by heuristics whose justification is unclear. We show that, to second order, the loss damage of quantizing a linear layer is $\frac12\operatorname{tr}(G\Delta A\Delta^\top)$ with output-gradient covariance $G$ and input covariance $A$. Under a diagonal $G$, a row-wise allocation over measured distortion–rate curves, solved under an exact byte ledger, is provably optimal, with certified duality gaps below $2\times10^{-6}$.*

*Element sensitivities are approximately rank-one in log space [R² = 0,965 on Qwen3-0.6B; [E04] on 8B–70B]. The dominant axis depends on the module: rows for query projections, columns for output and down projections. For key/value projections, sensitivity is dominated by the attention-sink token [89–90% of gradient energy], which can be protected for a few kilobytes.*

*On seven model families up to Llama-3-70B, the resulting allocator improves GPTQ at equal bytes at 3 bits (Llama-3-70B: 5,28 → 4,56 PPL; +2,7 zero-shot points, [3 seeds]). It stacks on rotation and AWQ, beats SliM-LLM in 2-D form, and [beats FIGFLEX/BAQ/Radio-style allocation rules under the same backend].*

*We further explain where allocation stops helping:*

- *at 4 bits, gains vanish because the bit set saturates, not because of high rate [restored with a shifted bit set, [E03]];*
- *at 2 bits, damage is governed by margin-crossing events whose probability scales as $\exp(-c\,4^{b})$ [[E09]], which second-order proxies cannot capture.*

## VIII.3 Đóng góp và ma trận claim–bằng chứng

| # | Claim | Nhãn hiện tại | Bằng chứng cần có | Thí nghiệm | Nếu thất bại |
|---|---|---|---|---|---|
| C1 | Định lý V.1: tier tối ưu cho K-FAC với G chéo; khoảng cách đối ngẫu chứng nhận được | [MATH] + [VSF] (T2) | Viết chứng minh; báo cáo gap trên mọi job | — | — |
| C2 | Độ nhạy hạng 1 trong log; trục phụ thuộc module; sink chi phối k/v | [PRE] | Lặp lại ở 8B, 70B | E04, E05, E06 | Giữ như phân tích trên mô hình nhỏ |
| C3 | Lợi đến từ output-Fisher, không chỉ từ phân tán | Thiếu | Control | **E01** | Pivot (VII.5.1) |
| C4 | Thắng GPTQ cùng byte ở 2–3 bit, 7 họ, đến 70B | [VSF] (70B 1 seed) | 70B 3 seed | E02 | Giảm claim 70B |
| C5 | Thắng các quy tắc phân bổ khác cùng backend | Thiếu | So sánh | **E20(a)** | Pivot (VII.5.2) |
| C6 | Cộng thêm được trên rotation, AWQ, backend mạnh | [VSF] cho rotation/AWQ-RTN; thiếu backend mạnh | — | E20(b) | Giới hạn claim |
| C7 | Chuyển sang lập luận (calibration đúng miền) | Thiếu | Lập luận | **E07** | Chỉ PPL/zero-shot |
| C8 | Luật hoà vốn: 4 bit không lợi do kẹp; khôi phục được bằng tập bit trượt | [MATH] + [HYP] | — | E03 | Chốt phạm vi 2–3 bit |
| C9 | Chế độ vượt biên: luật vách đá; proxy bậc hai thất bại | [MATH] + [HYP] | — | E08, E09 | Bỏ khỏi khung A |
| C10 | Kernel: ngang uniform ở M = 1 (và M ≥ 8 nếu đạt) | [PRE] (sau khi khoá) | Đo lại có đăng ký | E15 | Chỉ M = 1, nói rõ lần đăng ký trước trượt |

## VIII.4 Kế hoạch hình và bảng

| # | Hình hoặc bảng | Nội dung | Nguồn |
|---|---|---|---|
| F1 | Sơ đồ | Hai chế độ: đường ΔNLL và tỉ lệ lật theo b; vùng độ cong vs vùng vượt biên; vị trí 2/3/4 bit | E09 |
| F2 | Heatmap | $\log s_{rc}$ của q, o, down; phân rã hàng/cột | E04 |
| F3 | Biểu đồ | "Where the bits go": bit trung bình theo module × lớp (8B, 70B); có và không có bảo vệ sink | V14, E06 |
| F4 | Biểu đồ | ΔNLL theo bpw (Pareto) cho tier, GPTQ, SliM, FIGFLEX-rule, BAQ-rule | E20 |
| F5 | Biểu đồ | Luật hoà vốn: lợi dự đoán (CPU) so với đo được ở W2/W3/W4 với hai tập bit | E03 |
| F6 | Biểu đồ | KL vs MCC dự đoán Δacc (scatter, 12 cấu hình) | E08 |
| T1 | Bảng chính | PPL Wiki/C4 + zero-shot, 7 họ, W2g64/W3g128/W4g128 | V11–V14, E02 |
| T2 | Bảng | Control (E01) | E01 |
| T3 | Bảng | Trực giao: rotation, AWQ, backend mạnh | V13, E20(b) |
| T4 | Bảng | Lập luận | E07 |
| T5 | Bảng | Kernel và sổ byte | E15, V14 |

## VIII.5 Mô phỏng sáu reviewer (§11 của prompt)

### R1 — Lý thuyết

- **Điểm yếu:**
  - (a) Định lý V.1 "tầm thường": tách được + knapsack.
  - (b) Giả định G chéo đã bị bác (cross-row 0,32).
  - (c) Luật vách đá dựa trên nhiễu Gauss và σ ∝ 2^{-b}, chưa chứng minh.
- **Cách sửa:**
  - (a) Đóng góp không nằm ở chứng minh mà ở việc *xác định chính xác giả định* và đo từng giả định. Trình bày dưới dạng "giả định → hệ quả → kiểm chứng" (T1, T2, E04).
  - (b) Báo cáo thẳng cross-row 0,32. Thêm A-03 (cơ sở G) như phép kiểm. Nói rõ T1 chỉ đúng về thứ hạng.
  - (c) Đo σ(b) và c(b) trực tiếp (E09). Trình bày luật như mô hình có tham số được kiểm định, không như định lý.

### R2 — Quantization

- **Điểm yếu:**
  - (a) "Mixed precision đã có từ HAWQ; FIGFLEX, BitShare, BAQ, WaterSIC rất gần."
  - (b) "Ở 2 bit 73,7 PPL là vô dụng; TesseraQ 6,8 trên Llama-2-7B."
  - (c) Thiếu control random/shuffled.
- **Cách sửa:**
  - (a) E20(a): so mọi quy tắc phân bổ cùng backend và cùng sổ byte. Thêm bảng định vị (Phần III.2.3).
  - (b) Không claim 2 bit như phương pháp. Dùng 2 bit như "chế độ stress" minh hoạ chế độ vượt biên. Claim chính đặt ở 3 bit. Thêm backend mạnh (E20(b)).
  - (c) E01.

### R3 — LLM

- **Điểm yếu:**
  - (a) PPL không phải năng lực; chưa có lập luận dài.
  - (b) Mô hình cũ (Llama-2/3); thiếu Qwen3-8B, Llama-3.1/3.3, mô hình lập luận.
  - (c) 70B chỉ 1 seed.
- **Cách sửa:**
  - (a) E07 với calibration đúng miền, và báo cáo tỉ lệ cắt cụt.
  - (b) Thêm Qwen3-8B và R1-Distill-7B ở E07; Llama-3.1-8B ở E12.
  - (c) E02.

### R4 — Hiệu quả và phần cứng

- **Điểm yếu:**
  - (a) Tier chậm hơn ở M ≥ 8.
  - (b) Lần đăng ký tốc độ trước trượt; kết quả sau khi khoá có thể là overfit cấu hình.
  - (c) Không có INT2 MMA. "Bit trộn" chỉ có lợi ở decode.
- **Cách sửa:**
  - (a) E15. Nếu thất bại, chỉ claim M = 1.
  - (b) Đăng ký lại (V15-P6) với cấu hình kernel đã khoá **trước** khi đo trên GPU mới (L4 khác phiên, RTX khác máy).
  - (c) Thảo luận thẳng; trỏ tới A-06 như hướng tương lai có MMA gốc.

### R5 — Phương pháp luận

- **Điểm yếu:**
  - (a) Pooling DL với các cửa sổ chung đánh giá thấp phương sai (V11_AUDIT đã ghi).
  - (b) Nhiều ô, nhiều giả thuyết, nguy cơ p-hacking.
  - (c) Một số kết quả sau khi khoá (kernel, 2-D cùng byte).
- **Cách sửa:**
  - (a) Báo cáo song song t-test bảo thủ và bootstrap phân cấp (seed × cửa sổ).
  - (b) Đưa danh sách protocol khoá (V11–V15) vào phụ lục, kèm timestamp commit. Holm trong họ.
  - (c) Tách rõ "đăng ký trước" và "thăm dò" trong mọi bảng.

### R6 — Novelty

- **Điểm yếu:**
  - (a) Phần lý thuyết biên trùng 2608.06564 và 2604.19884.
  - (b) Sink: IntactKV đã giữ KV của pivot.
  - (c) Waterfilling đã có.
- **Cách sửa:**
  - (a) Trích dẫn và đối chiếu. Mô hình $m' = c\,m + \beta + \sigma\xi$ *bao gồm* margin shrinkage của 2608.06564 như trường hợp đặc biệt. Đóng góp mới là định luật 4^b và tách biệt KL so với lật (Bổ đề V.5).
  - (b) Đóng góp không phải là giữ KV sink, mà là phát hiện sink chi phối **Fisher của trọng số** k/v, và hệ quả cho phân bổ bit.
  - (c) Waterfilling liên tục thất bại (T3 ρ = 0,07). Đóng góp là lý thuyết rời rạc có kẹp và luật hoà vốn.

## VIII.6 Rebuttal pack (chuẩn bị trước)

1. Bảng "mọi quy tắc phân bổ cùng backend, cùng byte" (E20(a)).
2. Bảng control (E01) với tỉ lệ lợi giữ lại.
3. Bảng 70B 3 seed (E02) kèm C4, gồm cả cặp AWQ-RTN thua trên C4 (N14).
4. Bảng backend mạnh (E20(b)).
5. Danh sách protocol khoá và deviation.
6. Script tái lập một lệnh cho Llama-3-8B W3g128 (dưới 2 giờ trên L4).
7. Phụ lục negative results: SmolLM2, 4 bit, W2g128, FORQ, sigma-delta K, TV-NS V.

## VIII.7 Checklist NeurIPS (theo các mục của NeurIPS Paper Checklist; cần đối chiếu bản 2027 khi CFP ra)

| Mục | Trạng thái kế hoạch |
|---|---|
| Claims khớp kết quả | Ma trận VIII.3; chỉ claim ô có bằng chứng |
| Limitations | Mục riêng: 4 bit, 2 bit absolute, M ≥ 8, kiến trúc (MoE/VLM chưa), backend |
| Theory: giả định và chứng minh đầy đủ | Phụ lục chứng minh; liệt kê giả định (i)–(iii) |
| Reproducibility | Code qlab, protocol, seed, revision mô hình, sổ byte |
| Open access dữ liệu và code | Repo công khai (đã public); dữ liệu chuẩn |
| Chi tiết thực nghiệm | Phụ lục siêu tham số |
| Ý nghĩa thống kê | Bootstrap, Holm, 3 seed, MDE |
| Tài nguyên tính toán | Bảng GPU-h (V14 khoảng 42 h; V15 khoảng 420 h) |
| Code of Ethics | Không dữ liệu người; mô hình công khai |
| Broader impacts | Giảm chi phí suy luận (tích cực); lượng tử có thể làm mất căn chỉnh an toàn (CAQ, Q-resafe), nên đề xuất đánh giá an toàn sau lượng tử |
| Safeguards | Không phát hành mô hình mới có rủi ro |
| Giấy phép | Llama (Meta license), Qwen (Apache-2.0 / Qwen license, theo từng checkpoint), Phi (MIT), dataset (CC) — liệt kê |
| Tài sản mới | Code và checkpoint lượng tử, kèm tài liệu |
| Crowdsourcing / IRB | Không áp dụng |
| Khai báo dùng LLM | Theo chính sách NeurIPS 2027 (khai báo việc dùng AI agent trong nghiên cứu) |

## VIII.8 Lịch đến deadline

| Tuần (bắt đầu 14/12/2026) | Mốc |
|---|---|
| 1–3 | P0 xong; cổng K1, K2(a), K3 sơ bộ; quyết định khung (D-005) |
| 4–8 | P1 xong (E05, E06, E07, E08, E09); cổng K4, K5 |
| 9–12 | P2 (E10, E11, E12, E15, E19); hình F1–F6 |
| 13–16 | P3 có điều kiện; bản thảo đầy đủ v1; review nội bộ theo VIII.5 |
| 17–20 | Bản thảo v2; artifact; checklist |
| 21–22 | Nộp (deadline dự kiến giữa tháng 5/2027, **cần xác minh**) |
