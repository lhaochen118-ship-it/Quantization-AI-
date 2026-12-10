> ⚠️ **Đã cũ (05/12/2026), giữ làm lịch sử.** Trạng thái hiện tại xem `README.md` §Trạng thái và `experiments/qlab_docs/HANDOFF.md`.
> Lưu ý tên hướng: "A/B/C" ở file này và trong `docs/03_deep_dives/` (A = Tiered Waterfilling, B = Trajectory Anatomy, C = NPU one-step) **khác** "A/B/C" trong `handoff/` từ 10/12 (A = GPTQ-Babai, B = vector search query-aware, C = Tiered Waterfilling → c_Q).

# STATUS — cập nhật 2026-12-05

- **Giai đoạn:** P1 (Khảo sát, vòng 1 xong) → chuẩn bị P2 (pilot 72 giờ)
- **Hướng:** A (chính, 60%), B (song song, 25%), khám phá/track kỹ thuật (15%); C dự phòng
- **Rủi ro lớn nhất:** tốc độ scoop rất cao ở cuối 2026 (nhiều mảng bão hoà trong 3 tháng); lý thuyết vách có thể không khớp (R_crit < 1 bit)
- **GPU-giờ đã dùng:** 0 / ngân sách 3,000–5,500

## Việc tuần 1 (W1: 05/12 → 11/12)
1. Dựng `qlab/` (cấu trúc trong `docs/04_experimental_protocol.md` §1); unit test format INT2/4/8, MXFP4, NVFP4.
2. Tái hiện GPTQ, AWQ, QuaRot trên Llama-3.2-1B và Qwen3-1.7B (E-A0); sai lệch ≤ 0.1 PPL.
3. Đọc kỹ (mức "toàn bộ + code") và viết paper note: WaterSIC 2603.04956, HRQMM-II 2605.13768, 2611.01669, Great Inversion 2608.25188,
   HIGGS 2411.17525, LLVQ 2603.11021, ONPTQ 2609.36828, ReQAT 2606.15682, 2502.01754 (coupled generation).
4. Viết thẻ giả thuyết H-A1, H-A2, H-A3, H-B1 với dự đoán định lượng (trước khi chạy).
5. Xác minh mọi mục `[snip]` / `[unverified]` trong `docs/01_survey.md` sẽ được trích dẫn.

## Việc tuần 2–3 (cập nhật D-002: thêm pilot I-4 sigma-delta KV và I-2 length law, mỗi pilot ≈ 30 GPU-h)
- Pilot T1 (E-A1, E-A2, E-A3 thô) và pilot T2 (E-B0, E-B1 thu nhỏ) theo `docs/02_topic_selection.md` §4.
- Kiểm tra trùng lặp G2 (checklist §5). Cổng G2 dự kiến ~08/01/2027.
