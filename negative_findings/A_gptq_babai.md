# Kết quả âm / null — Hướng A: GPTQ = Babai nhiều layer

> Định dạng: [`README.md`](README.md). Tổng: 7 mục.

> Hướng A (GPTQ = Babai nearest plane mở rộng sang PTQ nhiều layer, QEP) negative về novelty: mọi ý chính đã có bài 2026 (đọc full text, thread novelty đồng ý độc lập).
> Không chạy thí nghiệm nào; Long chọn "Dừng A, dồn CPU sang B" lúc 08:45 UTC 10/12/2026, 4 tài khoản Kaggle chuyển sang B. Nguồn không có finding positive.

### A-1 — Hệ số lan truyền α theo layer bằng công thức đóng đã có
- **Bằng chứng:** CoreQ 2602.05902 (v3 11/2026); λ/tổng quát hoá OPTQ 2609.31560.
- **Độ tin cậy:** cao (đọc full text, kiểm độc lập bởi thread novelty).
- **Hàm ý:** không claim α theo layer là mới.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §4.2

### A-2 — Cận bù lỗi nhiều layer và phản ví dụ cho định lý QEP đã có
- **Bằng chứng:** 2610.16020.
- **Độ tin cậy:** cao.
- **Hàm ý:** phần cận sai số tích luỹ qua nhiều layer (QEP 2504.09629) không còn là đóng góp.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §4.2

### A-3 — Feedback theo metric downstream (Jacobian) và cực tiểu trace rotation+feedback đã có
- **Bằng chứng:** Revisiting Error Feedback 2610.18139: cực tiểu trace rotation+feedback = n·det(H)^{1/n}.
- **Độ tin cậy:** cao.
- **Hàm ý:** không theo hướng feedback theo Jacobian.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §4.2

### A-4 — Babai/Klein có ràng buộc hộp và refit scale ở bit thấp đã có
- **Bằng chứng:** OJBKQ (IJCAI 2026), JARQ 2609.38599, MPQ 2610.32127, SchurQuant 2608.15567 (+11.9 điểm zero-shot Qwen3-4B 2-bit).
- **Độ tin cậy:** cao.
- **Hàm ý:** Babai ràng buộc hộp không còn khoảng trống.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §4.2

### A-5 — Biến thể two-sided / Kronecker của GPTQ đã có
- **Bằng chứng:** GPTQ-2D 2607.27042, WaterKron 2609.14706.
- **Độ tin cậy:** cao.
- **Hàm ý:** bỏ hướng two-sided.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §4.2

### A-6 — Lý thuyết triệt tiêu lỗi xuyên layer (GAP-07 trong repo) đã có
- **Bằng chứng:** Why Does PTQ Work? 2609.11716.
- **Độ tin cậy:** cao.
- **Hàm ý:** GAP-07 không còn là khoảng trống.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §4.2

### A-7 — LLL / đổi thứ tự cho GPTQ gần như không còn dư địa
- **Bằng chứng:** 2611.01669: rotated GPTQ chỉ cách WaterSIC ~0.04 bit trên layer thật → gần như không còn gì để thắng bằng chọn thứ tự có bảo đảm.
- **Độ tin cậy:** cao (số liệu từ bài khác, không tự đo).
- **Hàm ý:** dừng A; không làm tiếp.
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §4.2, §3.6
