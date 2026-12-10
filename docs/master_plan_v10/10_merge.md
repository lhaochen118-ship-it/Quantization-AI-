# Phần X. Hợp nhất với tài liệu "V10-PROPOSAL" (bản PDF do chủ dự án cung cấp)

## X.1 Nguồn và cách hợp nhất

Chủ dự án gửi thêm một PDF 24 trang cùng tên tệp, ở đây gọi là **[U]**. Bản in đề "QUANTIZATION AI / RESEARCH PROGRAM · V10-PROPOSAL · 10 DEC 2026", tạo bằng WeasyPrint.

**Toàn văn [U] được giữ nguyên, không sửa, ở Phụ lục G** (cuối tài liệu này). Phần X làm bốn việc:

1. So sánh cơ sở bằng chứng của hai tài liệu.
2. Giải quyết các mâu thuẫn bằng dữ liệu.
3. Ánh xạ 30 hướng N01–N30 và các thí nghiệm của [U] vào kế hoạch này.
4. Ghi rõ những gì kế hoạch này **tiếp nhận** từ [U].

**Quy tắc hợp nhất.**

- Không ý tưởng nào của [U] bị bỏ âm thầm. Mỗi mục có một quyết định (giữ, gộp, hoãn, loại) kèm lý do.
- Khi hai tài liệu khác nhau, dữ liệu thực nghiệm thắng lập luận. Khi chưa có dữ liệu, ghi rõ là chưa quyết.

## X.2 Khác biệt về cơ sở bằng chứng

| Khía cạnh | [U] V10-PROPOSAL | Tài liệu này (V10.0-plan) |
|---|---|---|
| Phạm vi repo đã đọc | Cây `main` tại `0cd93c3` qua GitHub connector; không clone được; "chưa chạy LLM/GPU" | `main` (cùng commit) **và** nhánh `origin/gpu-tier-quant` (`d5c1cee`) với V10–V14, khoảng 280 job GPU |
| Trạng thái dự án | 0 GPU-h, Bước 5 BLOCKED, Phase 6 chưa mở | Hướng tier đã qua V11–V14 với protocol khoá; 70B đã chạy |
| Chẩn đoán đã chạy | NumPy, attention **tổng hợp**: noise shaping V giảm MSE tới 98% khi attention trơn, nhưng hại khi attention nhọn/xen kẽ | CPU, **LLM thật** (Qwen3-0.6B-Base): D-KFAC, D-KTOK, D-KTAIL, D-VNS (Phụ lục E) |
| Ưu tiên đề xuất | TV-NS (noise shaping Value cache): "ưu tiên thu thập thông tin, không phải main method" | Hybrid KRONOS-Tier + lý thuyết hai chế độ |

**Hệ quả.** [U] tự nêu rõ giới hạn của mình (trang 1–3: "không phải bản paper đã được xác nhận", "audit có phạm vi"). Phần lớn khác biệt về kết luận đến từ việc [U] không thấy nhánh GPU. Đây không phải lỗi phương pháp của [U].

## X.3 Mâu thuẫn chính và cách giải quyết

### X.3.1 TV-NS (ưu tiên của [U]): đã kiểm tra trên LLM thật, kết quả âm

[U] đề xuất kiểm tra TV-NS trước, với cổng T01: giảm ≥ 10% attention MSE trên hai họ, tín hiệu còn sau RTN đã tinh chỉnh. Có ba nguồn dữ liệu.

**(a) [VSF] V10, nhánh GPU, Qwen3-1.7B-Base, V 2 bit, B = 128, mô phỏng nhân quả chính xác.**
- Sigma-delta (α = 1) đạt PPL 9,57; bản clip 9,56; per-token 9,52; FP 9,39.
- Tức là ΔNLL +0,019 so với +0,014. **Không thắng, hơi xấu hơn.**

**(b) [PRE] D-VNS (phiên này, Qwen3-0.6B-Base, 3 × 2048 token WikiText-2 test, chỉ V bị lượng tử, K FP16, B = 32, grid per-token, feedback reset ở biên block đúng như writer của [U]).**

| V-bit | Quantizer | α | ΔNLL | So với α = 0 |
|---|---|---|---|---|
| 2 | per-token | 0 | +0,326 | — |
| 2 | per-token | 0,5 | +0,341 | xấu hơn 5% |
| 2 | per-token | 1 | **+0,703** | **xấu hơn 2,2×** |
| 2 | per-channel (block 32) | 0 | +0,378 | — |
| 3 | per-token | 0 | +0,034 | — |
| 3 | per-token | 0,5 | +0,043 | xấu hơn 27% |
| 3 | per-token | 1 | **+0,069** | **xấu hơn 2,0×** |
| 3 | per-channel (block 32) | 0 | +0,028 | tốt hơn per-token 16% |

**(c) Chẩn đoán cơ chế.** Mean temporal TV của mỗi hàng attention, tức $\sum_t|a_{t+1}-a_t|$ ở các vị trí > 256 và trung bình mọi lớp và head, là **1,16**.
- Giá trị tối đa của đại lượng này là 2, ứng với attention dồn vào vài token rời rạc.
- Attention thật vì vậy rơi vào chế độ **"spike/alternating"** trong chính bảng chẩn đoán của [U] (trang 7). Ở chế độ đó, [U] tự dự đoán feedback **có hại**: tỉ lệ MSE 1,37–1,88×.

**Kết luận** [VSF] + [PRE]:
- Định lý telescoping của [U] (trang 6) đúng về toán. Tuy nhiên, điều kiện để nó có lợi (attention trơn theo thời gian) **không** thoả trên attention LLM thật, xét theo trung bình.
- TV-NS bị hạ thành **một ô trong E11** (V-noise-shaping α ∈ {0,5; 1}), nhằm kiểm tra theo head. Có thể vẫn tồn tại một số head trơn, nhưng lợi tổng thể khi đó phải đến từ chọn α theo head (N06/N07 của [U]).
- Không cấp ngân sách T01–T07 (100 GPU-h trần của [U]).
- Nếu E11 cho thấy ≥ 20% head có TV < 0,3 **và** chọn α theo head cho ΔNLL < 0 có ý nghĩa, thì mở lại T02–T04 dưới dạng scope amendment.

### X.3.2 Trạng thái cổng (gate) và Phase 6

[U] giữ hệ thống cổng V8.6 (Bước 5 BLOCKED, Phase 6 chưa mở) và đề xuất tiếp tục pilot M04 (SEA → PGRE → CNRG) theo đúng thứ tự gốc. Nhánh GPU đã chạy hướng tier qua các protocol khoá V11–V14, tương đương Bước 6–10 theo HANDOFF của nhánh này.

**Đề xuất (chờ chủ dự án quyết, D-004):**
1. Công nhận các protocol V11–V14 là bằng chứng đã qua cổng cho hướng A (tier).
2. Giữ hồ sơ V8.6 làm lịch sử.
3. Không tự động chạy lại pilot M04:
   - PGRE đã được kế thừa bởi tier (sổ byte thật giải quyết lỗi "byte mismatch" mà [U] ghi nhận ở [R4]);
   - CNRG chỉ còn là công cụ;
   - SEA-PTQ chỉ chạy nếu chủ dự án muốn giữ nhánh on-policy (xem X.4, N11–N16).

Đây là điểm **duy nhất** mà hai tài liệu khác nhau về quy trình, và nó cần chữ ký của chủ dự án.

### X.3.3 Tài nguyên

- [U] ghi danh nghĩa 900 GPU-h/tuần (30 tài khoản × 30 h), chưa xác minh.
- Nhánh GPU (§11) cho thấy quota thực tế còn lại tại 10/12 thấp hơn nhiều.
- Kế hoạch này dùng khoảng 30 GPU-h/tuần (trần 460 h, kỳ vọng 420 h). Nếu quota thật gần 900 h/tuần, ưu tiên tăng seed và chạy song song P1–P2 sớm hơn, **không** mở thêm hướng.

## X.4 Ánh xạ 30 hướng N01–N30 của [U]

| [U] | Tên | Quyết định | Ánh xạ trong kế hoạch này | Lý do |
|---|---|---|---|---|
| N01 | Bản đồ TV của attention thật | **Gộp** | E11 (đo TV theo head); D-VNS đã đo trung bình 1,16 | Cần để xác định có head trơn không |
| N02 | Phổ temporal của lỗi | Gộp (phụ) | E11, phân tích phụ | Rẻ; chỉ có nghĩa nếu N01 tìm thấy head trơn |
| N03 | Residual saturation frontier | Hoãn | — | Phụ thuộc TV-NS |
| N04 | Page boundary sensitivity | Hoãn | — | Phụ thuộc TV-NS |
| N05 | Retrieval adversary | **Gộp** | E12 (NIAH với distractor) | Trùng mục tiêu luật độ dài |
| N06 | Leaky feedback minimax | Đã kiểm một điểm, âm | D-VNS (α = 0,5 xấu hơn α = 0); E11 theo head | Xem X.3.1 |
| N07 | GQA conflict | Hoãn | — | Phụ thuộc TV-NS |
| N08 | RoPE-conditioned K–V interaction | **Đã có dữ liệu** | [VSF] V10: feedback trên K làm sụp (cơ chế đuôi score); E11 factorial K × V | Điều [U] lo ngại là có thật |
| N09 | Rollback exactness | Hoãn | — | Chỉ cần nếu có writer state |
| N10 | Prefix transfer without refit | Gộp (nguyên tắc) | E07 (3 miền calibration) | Cùng câu hỏi chuyển miền |
| N11 | Signed branch value | **Gộp** | E08 bước 4 (hại sau fork, $h_t$ trong §II.5.2) | Cần để phân biệt lật có hại / vô hại |
| N12 | Uncertainty abstention | Giữ trong SEA (không ngân sách ở đây) | — | Chỉ nếu chủ dự án giữ SEA |
| N13 | Fork estimator coupling | **Gộp** | E08 (Gumbel-coupled, 2502.01754) | Cùng công cụ |
| N14 | Termination damage | **Gộp** | B-05 / E08; bằng chứng [VSF] V10: 54% câu trả lời bị cắt | Có dữ liệu ủng hộ mạnh |
| N15 | Fisher directional counterexample | Gộp | Bổ đề V.5 + E08; FORQ [DIS] | Lý thuyết đã có |
| N16 | Distribution-shift budget | Gộp (thiết kế) | E07 | — |
| N17 | Rate-cliff decomposition | **Gộp** | A-02 / E03 + E20 (so WaterSIC) | Trùng luật hoà vốn |
| N18 | Scale overhead crossover | Gộp | F-03, sổ byte trong E20 | — |
| N19 | Native discrete duality gap | **Đã có dữ liệu** | [VSF] T2: gap ≤ 1,9e-6 trên 146 job; mở rộng định dạng ở A-06/E16 | Phần INT đã xong |
| N20 | Outlier cost amortization | Gộp | E20 (OWQ/CLAQ-style) | — |
| N21 | Activation shift breaks rate order | **Gộp** | E07 (phân bổ chuyển miền) + E01 (oracle-Fisher) | Kiểm độ bền của phân bổ |
| N22 | Kernel Pareto reversal | **Đã có dữ liệu** | [VSF] N5: tier chậm hơn 6–18% ở M ≥ 8; E15 | Điều [U] dự đoán đã xảy ra |
| N23 | Gate/up cross term | Gộp (phụ) | E08 (tỉ lệ lật dấu gate) + CNRG như công cụ | Liên quan 2604.19884 |
| N24 | Intervention sparsity | Gộp (công cụ) | CNRG [PRE] R² 0,87–0,89 / 0,99 | — |
| N25 | Proxy-to-decision calibration | **Đã có dữ liệu** | [VSF] T3: proxy rời rạc ρ 0,60, dạng đóng ρ 0,07 | — |
| N26 | Nonlinear regime detector | **Gộp vào lõi** | B-02 / E09 (lý thuyết hai chế độ) | Cùng ý tưởng trung tâm |
| N27 | QAT code-cell transfer | Hoãn (dự phòng rủi ro cao của [U]) | — | Ngoài ngân sách; liên quan VI-22 |
| N28 | Shared-scale coupling | Hoãn | — | Như trên |
| N29 | Transfer uncertainty calibration | Hoãn | — | Như trên |
| N30 | Requantization path dependence | Hoãn | — | Như trên |

**Tóm tắt:** 13 gộp, 5 đã có dữ liệu ở nhánh GPU, 1 đã kiểm trong phiên này (âm), 10 hoãn, 1 giữ có điều kiện. Không mục nào bị loại mà không có lý do.

## X.5 Ánh xạ thí nghiệm của [U]

| [U] | Nội dung | Ánh xạ |
|---|---|---|
| A00 | Audit repo đầy đủ | Đã làm một phần trong phiên này (cả hai nhánh; Phần I). Agent vẫn phải lập crosswalk ID theo [U] (dùng X.4) |
| E00 | Admission: ghi GPU, driver, pin revision, hash split | **Gộp vào E00** của kế hoạch này (env.json, split_hashes.json) |
| T00 | Chạy lại `diagnostic.py` (tổng hợp) | Thay bằng D-VNS trên LLM thật; `diagnostic.py` của [U] không nằm trong repo nên không chạy lại được, ghi BLOCKED nếu cần |
| T01–T02 | Trace frozen, TV, α/B | Gộp vào E11 (một ô) |
| T03 | Factorial K × V | Gộp vào E11 |
| T04 | RULER retrieval | Gộp vào E12 |
| T05–T07 | Kernel writer, rollback, scale | Hoãn (phụ thuộc TV-NS) |
| S01–S03 | Pilot SEA | Theo quyết định D-004 của chủ dự án; mặc định không chạy (OnPTQ, QWER đã phủ phần lớn) |
| P01–P03 | Pilot PGRE | Thay bằng dòng tier (đã chạy V10–V14) |
| C01–C03 | Pilot CNRG | Công cụ; không pilot riêng |
| R01 | Tiered-RD oracle nhỏ | E03 + T2 đã có |
| G01 | Gate cross-term | E08 phụ |
| F01 | Cell-transfer | Hoãn |

## X.6 Những gì kế hoạch này tiếp nhận từ [U]

1. **Tính toán lực thống kê** (trang 18): khoảng 3 900 cặp cho hiệu ứng 2 điểm. Đã đưa vào §VI.1.3, bắt buộc báo cáo MDE.
2. **Hợp đồng đầu ra mỗi run và registry** (trang 20). Đã gộp vào §VI.1.6.
3. **Trạng thái BLOCKED và INCONCLUSIVE** là kết quả hợp lệ, không được coi là thành công. Đã đưa vào §VI.1.5 và IX.2.
4. **Đẳng thức telescoping cho V với feedback và phản ví dụ "spike"** (trang 6–7). Giữ như [MATH] đúng. Phản ví dụ chính là cơ chế giải thích kết quả âm của D-VNS.
5. **Seed dữ liệu tách rời 101/202/303** cho tác vụ tổng hợp và RULER. Đã dùng ở E10 và E12.
6. **Cảnh báo "3 tuần là mốc nội bộ"** và "deadline 2027 chưa xác minh". Đồng ý; xem §0.2 và §VIII.8.
7. **Prior art bổ sung** mà [U] nêu và kế hoạch này chưa có: ReadKV 2610.11245, Runtime-certified attention 2605.20868, ADKV (danh sách NeurIPS 2026), Sequential KV tries 2604.15356, MixKVQ (ACL 2026). Đã thêm vào Phụ lục B, nhãn "theo [U], chưa kiểm độc lập trong phiên này".

## X.7 Quyết định hợp nhất (ghi D-004b, chờ chủ dự án)

- Hướng chính vẫn là Hybrid (Phần VII). Đây là bằng chứng nghiêng hẳn về một phía, không phải sở thích. Các lý do:
  - TV-NS âm trên LLM thật (hai nguồn độc lập: V10 GPU và D-VNS);
  - tier dương trên 7 họ.
- [U] được lưu nguyên văn làm tài liệu lịch sử phiên bản V10-PROPOSAL (Phụ lục G).
- Ý tưởng và quy trình tốt của [U] đã được tiếp nhận (X.6).
