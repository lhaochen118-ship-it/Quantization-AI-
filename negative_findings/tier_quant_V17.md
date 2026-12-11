# Kết quả âm / null — V17

### V17-N1 — Lỗi của seqnorm trên Llama-3-8B W2 KHÔNG nhìn thấy được trong proxy pooled: không phải lỗi bộ ước lượng (CPU, thăm dò)
- **Bằng chứng** (`v16w4-conf-l8-w2g64-s0`, `results.jsonl`):
  - Δ_dec = J_f0(a_seqnorm) / J_f0(a_tier) = 1,03; MoM 1,02.
  - Tức là theo chính proxy pooled, ba phương án gần như ngang nhau.
  - Nhưng NLL C4 thật: tier 3,836; MoM 3,892; seqnorm 4,029 nats (+0,19). PPL WikiText: 51,9 / – / 74,3.
- Qwen2.5-3B W2 cũng vậy, mức nhỏ hơn: Δ_dec 1,00, seqnorm +0,03–0,05 nats.
- **Hàm ý:**
  - Giải thích "seqnorm bỏ mất tín hiệu hiếm có thật" **không** được hỗ trợ: nếu đúng, Δ_dec phải lớn.
  - Lỗi nằm ở độ trung thực của proxy cộng tính ở W2 (finite-bit, tương tác), tức chế độ η của PDF §04.
  - Mọi quy tắc reweight chỉ dựa vào proxy (β, CIR thuần proxy) đều không phân biệt được các phương án ở đây. Cần đo NLL thật (M3 FAR / E11).
- **Đã đăng ký thành dự đoán P1–P3** trong `PROTOCOL_V17_W1.md` §5. Sẽ xác nhận hoặc bác bỏ bằng E03 (3 seed).
- Mới có 1 seed.
