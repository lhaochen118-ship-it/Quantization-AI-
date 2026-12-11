# PROTOCOL V17 — Wave 3 (đăng ký trước khi chạy; chủ dự án duyệt 11/12/2026 ~16:00 UTC)

Câu chuyện W3, theo kết quả W1–W2 (V17-A2, A4, A5, N4):
1. Phương pháp chính là **bộ chọn trên A**: chọn trong các ứng viên {tier, b25, b50, b75, b100, mom8} bằng NLL thật trên C4-val A = windows [0, 128), báo cáo trên B = [128, n).
2. **DARQ-K2** chỉ là bộ lọc rẻ, chạy trên CPU từ dump.
3. Ở W2, proxy bậc hai sai chiều (V17-A4), nên thử **FAR** (PDF M3 / E12).

Thống kê như W2: cụm 8 window, bootstrap ghép cặp, p một phía có hiệu chỉnh +1, Holm trong từng job. Tập final (C4-val doc ≥ 2000) vẫn không chạm, để dành cho E23. Plan: `experiments/qlab/plan_v17.json`, id `v17-far-*` và `v17-h-*`.

## E12 — FAR (M3, I22), `v17-far-{l8,q4b}-w2g64-s{0,1,2}`

**Thiết lập:**
- **Neo a0:** tier (`tier_row_fisher_234`). Cùng job chạy luôn b25…b100 và mom8, nên bộ chọn trên A là đối chứng ngay trong job.
- **Move:** một khối hàng của một ma trận, +1 bit ("up") hoặc −1 bit ("down") so với a0, tier nằm trong {2, 3, 4}. Chi phí mỗi khối ≈ 1e-4 × ngân sách bit. Các khối rời nhau.
- **Phương án thay thế:** GPTQ lượng tử các hàng thay thế bằng chính Hessian của lượt neo. Vì các hàng GPTQ độc lập khi cho trước H (đã kiểm trong `test_v17.w3_far`), mỗi query chỉ cần thay hàng tại chỗ.
- **Query:** đo NLL trung bình trên 32 window C4-train độc lập, seed 7000 + s. Tập này khác calibration và không phải A hay B.
- **Pool proxy:** khối tốt nhất theo hiệu suất Fisher × E gần biên, phân tầng vòng tròn qua 7 loại module, 64 up + 64 down.
- **Pool ngẫu nhiên:** 64 + 64 khối cùng chi phí, ở module ngẫu nhiên.

**Ba thủ tục, cùng ngân sách 64 query:**

| Thủ tục | Cách làm |
|---|---|
| `far` | Đo đơn lẻ 28 up + 28 down đầu pool proxy. Ghép cặp theo **lợi/lỗ đo thật** trên mỗi bit (lợi up phải lớn hơn lỗ down). Kiểm tổ hợp; nếu không tốt hơn a0 thì giữ nửa đầu, tối đa 8 lần kiểm. |
| `dswap_prox` | Leo đồi trực tiếp: 64 cặp (up_i, down_i) từ pool proxy, nhận nếu NLL fit giảm. |
| `dswap_rand` | Leo đồi trực tiếp với 64 cặp ngẫu nhiên. |

- Mọi thủ tục chỉ được dùng phần bit còn dư của a0; byte được assert.
- Mỗi phương án cuối được GPTQ tuần tự lại từ đầu rồi đánh giá như mọi biến thể khác.

**Sai lệch so với PDF:** không re-anchor giữa các vòng (0 lượt GPTQ trung gian). Lần lượng tử lại cuối cùng chính là lần re-anchor duy nhất.

**Gate (E12, đã đóng băng):** lợi trên B của FAR so với a0 phải ≥ 1,15 × max(lợi của dswap_prox, dswap_rand) trên trung bình 6 ô, và tốt hơn a0 có ý nghĩa ở ≥ 3/6 ô. Ngược lại: kill FAR.
- So thêm với bộ chọn trên A (thông tin, Gate B).
- **H-E12:** ở W2, đo thật thắng proxy (`far` > `dswap_prox` không đo đơn lẻ) vì V17-A4 cho thấy phần finite-bit lấn át.

## E18 — họ mới, giữ nguyên quy tắc, `v17-h-{m7,q7,l31}-w{3g128,2g64}-s{0,1,2}`

- **Model:** Mistral-7B-v0.3, Qwen2.5-7B, Llama-3.1-8B. Được stage thành bản copy public, cùng tiền lệ L8.
- **Ứng viên:** giống hệt W1 (gptq, tier, b25…b100, mom8); dump DARQ `c4_multi_s{1000+s}` ở W3.
- **Quy tắc đóng băng:** bộ chọn trên A và DARQ-K2. Không chỉnh tham số nào theo model.

**Gate (Gate C):**
- Bộ chọn trên A không tệ hơn tier trên B quá +0,002 nats ở mọi ô.
- Trung bình lợi ≤ 0 ở cả W2 lẫn W3.
- Báo cáo riêng ô tệ nhất và tỷ lệ chọn tier.
- DARQ-K2 so với bộ chọn: giữ ≥ 80% lợi ích với ≤ 50% số lần eval.

**Phản ví dụ được ghi lại nếu xảy ra:** bất kỳ ô nào bộ chọn tệ hơn tier có ý nghĩa sau Holm.
