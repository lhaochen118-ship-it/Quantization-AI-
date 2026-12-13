# research/ — chương trình song song V17.5 (CKVC) và V17.6 (CellGuard)

Bắt đầu 11/12/2026 theo Research Master Prompt V17.5 & V17.6 (chủ dự án). Độc lập với V17 DARQ/CIR (branch `17`, Agent khác).
Nguồn handoff: `../handoff/V17.5_V17.6_combined/` (SHA-256 manifest đã kiểm, khớp 100%).

| Thư mục | Nội dung |
|---|---|
| `V17.5_CKVC/` | Track A — KV cache: Causal Key–Value Error Compensation. KB 14 file + `code/ckvc/` + `results/` |
| `V17.6_CellGuard/` | Track B — W/A gauge geometry & calibration generalization. KB 14 file + `code/cellguard/` + `results/` |
| `shared/lmio.py` | Hạ tầng dùng chung: tìm asset Kaggle, nạp model, lấy mẫu tài liệu C4/GSM8K/code |
| `ops/kq.py` | Launcher Kaggle gọn: lấp 2 GPU + 5 CPU mỗi tài khoản theo thứ tự, gap 1,6 s, 429 backoff, phân loại lỗi, ẩn danh `kNN` |
| `FINAL_REPORT_V17.5_V17.6.md` | **Báo cáo cuối (13/12):** kết quả, giả thuyết, suy luận, giới hạn, hướng tiếp của cả hai track — đọc trước tiên |
| `ops/README.md` | **Vận hành launcher:** biến môi trường, alias dataset, quy trình khởi động lại / watcher / hẹn giờ / commit; `ops/tools/` (tải asset HF, sinh lại registry) |
| `shared/eval_dataset/`, `shared/heldout_assets/` | Mô tả dataset Kaggle công khai `@EVAL` và manifest 2 model kiểm định E12 |
| `ops/state_anon.json` | Trạng thái job (ẩn danh), dùng để khôi phục khi container mất |

Tách track: hai thư mục, hai plan (`code/plan_v175.json`, `code/plan_v176.json`), hai bộ KB/gate/decision log; cùng branch git
`claude/adoring-knuth-kq9at3` (branch được cấp cho phiên này) để không đụng branch `17`.

Quy tắc vận hành: `../CLAUDE.md`, `../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`, `../experience_faults/`. Token Kaggle/HF chỉ qua biến môi trường.
Chạy: `QR_ACC="<token1> <token2> ..." QR_SHARED_DS=<owner/slug> python3 research/ops/kq.py loop research/*/code/plan_v17*.json`.
