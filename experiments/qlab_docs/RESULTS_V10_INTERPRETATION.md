# V10: diễn giải kết quả (ngày 2026-12-08)

Số liệu gốc nằm ở `RESULTS_V10.md` (do `qlab/analyze.py` sinh) và `results_tables.json`. File này chỉ diễn giải. Các kết quả dương, null và âm được báo cáo như đã chạy.

## 0. Mức bằng chứng: đọc trước

- **Đây là bằng chứng dev, chưa phải confirmatory.** Giao thức chưa được khoá trước khi chạy và chưa có tập xác nhận chưa từng nhìn. Xem `sources/hmm_develop/experience/02`, gap 1–3 trên `main`.
- **Mỗi ô dùng 1 seed calibration.** CI trong bảng là bootstrap theo cửa sổ đánh giá, nên chỉ phản ánh biến thiên của tập test, không phản ánh biến thiên do calibration. Cần ≥ 3 seed cho các ô chính trước khi viết claim.
- **Cách chọn biến thể (A23).**
    - Biến thể tier được chọn theo PPL C4, rồi báo cáo trên WikiText-2.
    - Best-GPTQ là tốt nhất trong {act-order bật/tắt, fp16/fp32, damping}, chọn trực tiếp trên wt2. Cách chọn này có lợi cho baseline.
- **Biến thể post-hoc (†).**
    - `tier_row_fisher_234` (chỉ dùng 2/3/4 bit), `-gptqnoact` và các job `-rtx` được thêm sau khi đã thấy kết quả.
    - `kcal` được thêm vào rồi bị bỏ: không thắng ô nào trong 14 ô của q17b và smol17.
- **Mỗi ô = một lần chạy nhất quán (A28).** Với Qwen3-4B, số của job `-rtx` được ưu tiên hơn số còn sót lại từ job T4 bị kill.

## A. Lượng tử hoá trọng số: tier_row_fisher so với best-GPTQ, cùng ngân sách bpw thực

Tóm tắt: biến thể tier chọn trên C4 so với best-GPTQ, đo bằng ΔNLL trên WikiText-2 kèm CI 95% (âm = tier tốt hơn).

| Ô | Qwen3-1.7B-Base | Qwen3-4B-Base | SmolLM2-1.7B |
|---|---|---|---|
| W2g128 | **−1.10** [−1.23, −1.01] | ≈0 (−0.004 [−0.032, +0.024]) | *cả hai sụp* (PPL tier 1938, GPTQ 28 871) |
| W2g64 | **−0.37** [−0.40, −0.35] | **−0.23** [−0.25, −0.21] | **thua** +0.51 [+0.23, +0.74] |
| W2g32 | **−0.54** [−0.57, −0.52] | **−0.35** [−0.36, −0.34] | **−0.40** [−0.47, −0.35] |
| W3g128 | **−0.081** | **−0.025** | **−0.040** |
| W3g64 | **−0.052** | **−0.021** | **thua** +0.008 [+0.004, +0.013] |
| W3g32 | **−0.049** | **−0.024** | **−0.028** |
| W4g128 | **−0.012** | ≈0 (−0.001 [−0.003, +0.001]) | ≈0 (+0.007 [−0.002, +0.018]) |
| **Tổng** | **7 thắng / 7** | **5 thắng, 2 hoà, 0 thua** | **3 thắng, 2 thua, 1 hoà, 1 sụp** |

**Diễn giải:**
- **Phân bổ bit theo hàng dùng Fisher-output (tiered waterfilling) thắng GPTQ ở chế độ 2–3 bit trên cả hai model Qwen3.** Mức thắng giảm dần khi tăng bit; ở 4 bit gần như bằng không. Như vậy giá trị chính nằm ở dải 2–3 bpw.
- **Không phổ quát:** SmolLM2 thua ở W2g64 và W3g64. Trên ΔNLL C4, W2g64 không có ý nghĩa thống kê (+0.10 [−0.23, +0.37]). Cần giải thích bằng cơ chế: phân tán Fisher giữa các hàng của SmolLM2 có hẹp hơn không? Đây là kiểm tra tiền đề, CCBF lesson trong `sources/hmm_develop/experience/02`. Chưa làm.
- **W2g128** là chế độ sụp: Qwen3-1.7B có PPL tier 90 và GPTQ 270. Thắng ở đây (−1.10) là thắng giữa hai mô hình đều hỏng, không nên dùng làm claim chính.
- **Mỗi thành phần đóng góp bao nhiêu:**
    - `tier_row_mse` sụp ở mọi ô, nên trọng số Fisher-output là cần thiết.
    - Phân bổ theo hàng tốt hơn theo lớp (`tier_layer_fisher`) ở hầu hết các ô.
    - Ràng buộc {2,3,4} bit (`_234`†) thường tốt nhất ở 2–3 bit. Đây là biến thể post-hoc, cần được đăng ký trước trong protocol.

## B. FORQ (chọn dữ liệu calibration theo Fisher-output) trên GSM8K: kết quả NULL cho cơ chế

| Model / bit | C4 | **FORQ-fisher** | onpolicy | random_perm | margin | bf16 |
|---|---|---|---|---|---|---|
| Qwen3-1.7B W4 | 0.769 | 0.804 | 0.820 | 0.801 | 0.806 | 0.821 |
| Qwen3-1.7B W3 | 0.265 | 0.721 | 0.723 | 0.716 | 0.716 | 0.821 |
| Qwen3-4B W3 | 0.792 | 0.886 | 0.899 | 0.895 | 0.897 | 0.918 |

- **Kết quả dương (rất mạnh):** calibration cùng miền (GSM8K) so với C4.
    - Qwen3-1.7B W3: accuracy từ 0.265 (54% câu trả lời bị cắt cụt) lên khoảng 0.72.
    - McNemar: p < 0.001 ở 2 trong 3 trường hợp, p = 0.003 ở trường hợp còn lại.
- **Kết quả null cho FORQ:** chọn mẫu theo Fisher **không hơn** chọn ngẫu nhiên, theo margin hay onpolicy.
    - Tất cả p ≥ 0.14.
    - FORQ-fisher thấp hơn onpolicy ở cả 3 trường hợp; so với random_perm và margin thì lúc hơn lúc kém, chênh lệch đều ≤ 0.011.
    - Kết luận trung thực: lợi ích đến từ **miền dữ liệu**, không đến từ **cách chọn**. Không claim FORQ.

## C. Lượng tử hoá KV cache (mô phỏng causal chính xác, residual FP gồm 128 token)

- **Key nhạy hơn value rất nhiều.** Qwen3-1.7B 2-bit:
    - Chỉ lượng tử V: ΔNLL +0.01 đến +0.02.
    - Lượng tử K: ΔNLL từ +0.10 (per-channel) đến +0.56 (per-token).
- **Với K, per-channel (kiểu KIVI) là tốt nhất.** DCT theo khối và top-k đều kém hơn.
- **Sigma-delta trên K sụp** (PPL 10⁴), kể cả bản clip `sdc`. Cơ chế đã được xác minh (`KV_SD_MECHANISM.md`):
    - Error feedback làm **đuôi dương** của sai số score tăng 4–13×.
    - Vài key bị lượng tử nhận score cao sai và **chiếm toàn bộ softmax mass**.
    - Đây là kết quả âm có giá trị: các phân tích dựa trên MSE/phương sai không thấy được chế độ hỏng này.
- **Sigma-delta trên V** an toàn nhưng **không thắng** per-token (+0.019 so với +0.014). Giả thuyết noise-shaping cho V không được ủng hộ.
- **Luật theo độ dài ngữ cảnh (X-I2, ctx 8k):**
    - K per-token: sai số tăng mạnh theo vị trí (2 bit: 0.34 → 1.22 nats từ [0, 512) đến [4k, 8k)).
    - K per-channel tăng nhẹ (0.10 → 0.17).
    - V gần như phẳng.
    - Nghĩa là sai số K tích luỹ theo ngữ cảnh. Hàm ý: ngân sách bit cho K nên tăng theo độ dài ngữ cảnh.

## D. CNRG: cấu trúc tương tác giữa các block (Qwen3-0.6B, RTN W3, 447 tập con)

- Mô hình **cộng tính** giải thích R² = 0.87–0.89.
- Thêm **tương tác cặp** thì R² = 0.99. Tương tác nhỏ nhưng có hệ thống: 74–80% mang dấu dương, tức hỏng chồng hỏng.
- **Block cuối (27) chiếm tỷ trọng lớn nhất**: ΔL 0.19, gấp khoảng 4 lần block đứng thứ hai.
- **Chuyển giao C4 → wt2 ở mức vừa:** Spearman 0.66 cho ΔL đơn, 0.52 cho I_ij.
- Hàm ý: phân bổ bit theo lớp nên dùng mô hình cặp, hoặc tối thiểu xử lý riêng các block đầu và cuối. Kết quả này mới có trên một model nhỏ với RTN.

## E. Việc tiếp theo, xếp theo tác động lên claim

1. **≥ 3 seed calibration** cho các ô chính (W2g32, W2g64, W3g128, W3g64) × {Qwen3-1.7B, Qwen3-4B}. Gộp kết quả bằng DerSimonian–Laird và hiệu chỉnh đa so sánh bằng Holm theo họ.
2. **Khoá PROTOCOL rồi mới chạy confirmatory:**
    - Model chưa từng nhìn: Llama-3.2-3B hoặc Qwen2.5-3B.
    - Tập đánh giá chưa nhìn: tập thứ ba.
    - Đăng ký trước `tier_row_fisher_234` là biến thể chính.
3. **Kiểm tra tiền đề trên SmolLM2:** đo phân tán Fisher giữa các hàng và tương quan với mức thắng/thua, để giải thích 2 ô thua.
4. **Bổ sung control và baseline:**
    - Control: random-tier, shuffled-Fisher, oracle allocation.
    - Ít nhất 1 baseline mixed-precision cùng bpw thực (SliM-LLM, OWQ hoặc kiểu HAWQ).
5. **KV:** thử error feedback trong metric có trọng số theo query, nhằm chặn trực tiếp phần đuôi của q·e. Đây là bước tiếp nối tự nhiên của phát hiện ở mục C.
