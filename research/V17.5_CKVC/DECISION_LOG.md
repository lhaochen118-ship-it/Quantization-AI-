# V17.5 CKVC — DECISION_LOG (append-only)

| ID | Ngày (UTC) | Quyết định | Lý do / bằng chứng |
|---|---|---|---|
| D-175-01 | 11/12 09:10 | Base = `81a9ff28` (V16 snapshot, theo README handoff) merge vào branch phiên `claude/adoring-knuth-kq9at3`; code ở `research/V17.5_CKVC/`, không sửa `experiments/qlab` của V16/V17 | Handoff yêu cầu branch riêng từ 81a9ff28; harness chỉ cho push branch phiên; tách thư mục tránh xung đột với branch `17` |
| D-175-02 | 11/12 09:12 | Gộp E00–E03 vào **một job/(model, seed)** dùng chung một lượt trace; E00 là bản 2 tài liệu của cùng code, chạy trước, job w1 phụ thuộc E00 | T2 (không lặp pha chung); E01/E02/E03 cùng traces. Số job vật lý giảm (12 thay vì 36) nhưng mọi arm/đối chứng giữ nguyên |
| D-175-03 | 11/12 09:12 | Model wave 1: Qwen3-1.7B-Base, Qwen3-4B, Llama-3.2-3B-Instruct (`unsloth/` mirror, không gated). Llama-3.1-8B-Instruct dời (chưa stage offline; cần GPU lớn) | Đúng 3 core của kế hoạch; model thứ 4 chờ GPU |
| D-175-04 | 11/12 09:12 | Tiền đăng ký E02: tile B=64, tiles s∈{0,256,640,1024,1408}, T=2048, K per-channel/V per-token g32 fp16 scale; cửa sổ ±1 code, 3 sweeps; proxy chính = **mix** (prefix 64 vị trí phản thực + dictionary train 64 + key-probe 64, × nhóm GQA); eval near = 256 vị trí ngay sau tile, far = 64 vị trí từ e+512; sharp = hàng có khối lượng tile ≥ 0.2; oracle (fit near chẵn, eval near lẻ) chỉ là DIAGNOSTIC | Khoá trước khi thấy dữ liệu LLM |
| D-175-05 | 11/12 10:45 | Huỷ 7 job CPU kẹt QUEUED > 1,5 h trên tài khoản RTX, chuyển sang tài khoản T4-only (t01): 1.7B chạy T4 fp32 CUDA, còn lại CPU | QR-A01 |
| D-175-06 | 11/12 10:52 | Thêm đối chứng bắt buộc từ audit G1: `kq_mix` (chọn mã K hợp lệ ±1 theo H = Σqqᵀ của proxy — sửa phía Key cùng bytes, kiểu SQuat) và `kq_ck_mix` (K-swap rồi CKVC); thêm đặc trưng ȳ-dispersion (H175-5) | NOVELTY_ANALYSIS O2: "sửa Key trực tiếp có thể thắng"; objective CKVC trùng Attention Matching §3.2 ⇒ đóng góp phải là phiên bản rời rạc/causal/same-bytes + trần/chuyển giao |
