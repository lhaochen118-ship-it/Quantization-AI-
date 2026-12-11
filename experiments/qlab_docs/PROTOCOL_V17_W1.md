# PROTOCOL V17 — Wave 1 (E01 + E02 + E03), đăng ký trước khi chạy

_Đóng băng: 11/12/2026, trước khi đẩy bất kỳ job V17 nào. Mọi thay đổi sau thời điểm này phải ghi thành mục "Sửa đổi" có ngày, kèm lý do, không xoá nội dung cũ._

Nguồn: `handoff/V17/Quantization_AI_V17_NeurIPS_Research_Breakthrough.pdf` (§14 E01–E03, §20 DAG, §22 thống kê). Base: V16 `81a9ff2`. Code: `qlab.py` (agg="multi"), `jobs.py` (spec `*_multi`, `c4A/c4B`, `tierPlan__`), `make_plan_v17.py` → `plan_v17.json` (24 job, ước tính 56 GPU-h).

## 1. Thiết kế gộp (lý do tiết kiệm)

- Fisher và đường cong E chỉ phụ thuộc (model, calib seed), không phụ thuộc ô W2/W3, vì tier group luôn là 128. Mỗi (model, seed) chỉ có **một** T-job (W3g128) dump `u_s = z_s/T_s` (bf16) và telemetry. Job W2 chỉ tính phương án và NLL.
- Một lượt backward cho ra mọi estimator `f_β = Σ_s z_s / T_s^β` với β ∈ {0; 0,25; 0,5; 0,75; 1}, cộng MoM8. Test `test_v17.py` chứng minh: β = 1 cho kết quả **trùng bit** với seqnorm V16, MoM8 trùng MoM V16, β = 0 trùng Fisher chính.
- **E01 chạy song song** với E02/E03 trong cùng job (gptq và `tier_row_fisher_234` cũng là cấu hình V16). Gate E01 vẫn có hiệu lực tuyệt đối: chưa xét E01 thì không đọc kết quả E02/E03 nào. Nếu E01 trượt, mọi kết quả wave 1 bị đánh dấu INVALID.

## 2. E01 — Audit / parity

- **Ô:** Q4B và L8, W3g128, s0 (thêm s1, s2 nếu có số V16 tương ứng).
- **Tiêu chí đạt:**
  - PPL WikiText-2 và C4 của `gptq` và `tier_row_fisher_234` khớp V16 trong ±0,5%. Kỳ vọng là khớp bit-exact, vì V16 có `fisher_det` và các lần chạy lại V16 đã bit-exact (xem finding V17-A0b).
  - Bitmap `alloc_tier_row_fisher_234.pt` trùng V16.
  - Bitmap `tierF__c4_multi__b100` trùng `alloc_tierF__c4_seqnorm.pt` của V16. Nếu khác ở dưới 0,1% số hàng do thứ tự cộng số thực: ghi lại, không chặn.
- Ghi `fisher_ctx`, `dtype`, `loss_scale`, `calib_sha256`, `eval_sha256`, `release_sha` (đã có trong `provenance.json`).
- **Trượt:** dừng wave, sửa, chạy lại.

## 3. Phân chia dữ liệu (đóng băng)

| Tập | Định nghĩa | Vai trò |
|---|---|---|
| fit | 128 chuỗi C4-train, `calib_c4(seed)` | Hessian GPTQ, Fisher, đường cong E |
| fit-heldout | 128 chuỗi C4-train, seed 1000+s | cross-fit, dự báo contrast (E02) |
| fit-512 | 512 chuỗi; 128 chuỗi đầu = fit | nested scaling offline (I04) |
| wt-train | WikiText-2 train | chuyển miền (I15) |
| **A** (selection) | C4-val windows [0, 128) | chọn β / phương án |
| **B** (confirmation) | C4-val windows [128, 256) | xác nhận phương án đã khoá |
| WikiText-2 test | 146 windows | **chỉ để lịch sử / thăm dò**; đã bị nhìn nhiều lần ở V15/V16, không làm bằng chứng xác nhận |
| final | C4-val doc ≥ 2000 (chưa từng dùng) | **không chạm** cho tới E23 |

- Window C4-val là chuỗi các document nối liền. Bootstrap theo **cụm 8 window liền nhau**, coi mỗi cụm như một cụm document.
- `c4A_multi` là Fisher tính trên A, **chỉ dùng chẩn đoán** (target Fisher của Prop. 2). Không dùng để fit rồi chấm điểm cũng trên A.

## 4. E02 — Telemetry theo chuỗi

- **Đo:** T_s, T theo loại module, năng lượng theo vị trí (p0, p1–3, p4–63, p64–511, p512+), ESS, top-k mass, u_s.
- **H-E02 (đăng ký):** Δ_dec = J_f0(a_β=1) / J_f0(a_β=0), một thống kê chỉ dùng dữ liệu fit, dự báo phương án pooled thua seqnorm trên A **tốt hơn** ESS và top-1% row mass. Đo bằng AUC / Spearman giữa các ô (model × seed × cell).
  - Gate: thắng cả hai đối chứng ở ≥ 2 họ model, hoặc ghi nhận là thất bại.
- **H-E02b (Prop. 1, đăng ký):** chiếu Cov(T,u)/E[T] lên contrast của phương án `D(a_1) − D(a_0)` dự báo dấu của chênh NLL thật trên A trong ≥ 80% ô có |chênh| > 0,005 nats.

## 5. E03 — Họ β + fallback

- **Ô:** Q4B W2/W3, L8 W2/W3, Q25 W2, mỗi ô s0–2.
- **Phương án:** gptq, tier (β = 0), β = 0,25 / 0,5 / 0,75 / 1, MoM8.
- **Quy tắc chọn (khoá trước):** chọn trên A theo NLL trung bình. Ứng viên gồm 5 giá trị β, MoM và gptq làm anchor. Phương án thắng được khoá, rồi báo kết quả trên B so với tier, seqnorm và gptq.
- **Gate (theo PDF):**
  - L8 W2: phương án chọn lấy lại ≥ 80% phần thua của seqnorm so với tier trên B.
  - Q4B W3: giữ ≥ 90% phần lợi của seqnorm so với tier trên B.

**Dự đoán đăng ký trước (từ phân tích A0, chưa có số liệu V17):**

- **P1:** không có β **cố định** nào đạt cả hai gate. Lý do: L8 W2 cần β ≈ 0, Q4B s0 cần β ≈ 1.
- **P2:** bộ chọn theo A đạt cả hai gate. Đây là "validation selector đơn giản" mà DARQ/CIR phải thắng ở Gate B.
- **P3:** ở L8 W2, Δ_dec của mọi β nằm dưới 1,1, nhưng chênh NLL thật giữa các β vượt 0,05 nats. Đây là chế độ "proxy không trung thực" (finite-bit). Mọi quy tắc chỉ dựa vào proxy (không đo NLL) đều không phân biệt được các phương án ở đây, nên M3/E11 được ưu tiên.
- **P4:** ở Q4B s0 (W2 và W3), Δ_dec > 2, và β tối ưu trên A ≥ 0,75.
- Kết quả không khớp dự đoán được ghi vào `negative_findings` như một phản bác.

## 6. Thống kê

- Chênh lệch theo cặp per-window (nats/token). Bootstrap theo cụm (mục 3), B = 10000. p-value một phía có hiệu chỉnh +1 (không bao giờ ra p = 0).
- Seed là bản lặp calibration: báo cáo từng seed và trung bình; bootstrap seed ở tầng ngoài khi claim độ bền theo seed.
- Holm trên các giả thuyết chính: H-E02, H-E02b, E03-gate-L8W2, E03-gate-Q4BW3.
- Mọi kết quả thăm dò (WikiText, các ô ngoài danh sách trên) được dán nhãn "exploratory".

## 7. Ngân sách và dừng

- **GPU:** trần W1 là 180 GPU-h (PDF §20); plan dùng 56 GPU-h.
- **Quota đo lúc đăng ký:** 22 tài khoản, ≈ 570 h, reset 12/12 00:00 UTC.
- Job lỗi CODE: NEEDS_FIX, giữ các job anh em (QL-A58).
- Không dùng L4. RTX chờ quá 35 phút thì huỷ (quy tắc vận hành).
