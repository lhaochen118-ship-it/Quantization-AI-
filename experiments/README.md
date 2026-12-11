# experiments/ — code, tài liệu và kết quả thực nghiệm

Chỉ còn dòng thực nghiệm GPU (các hướng chỉ chạy CPU đã tách ra khung chat khác). Quy tắc chạy chung: [`../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`](../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md).

## 1. Dòng qlab V10–V14: PTQ LLM có phân bổ bit theo tầng (tier), chạy GPU Kaggle

| Đường dẫn | Nội dung |
|---|---|
| `qlab_docs/HANDOFF.md` | Handoff đầy đủ của V10–V14: phương pháp, giả thuyết, kết quả, diễn giải, rủi ro reviewer, cách chạy lại |
| `qlab_docs/PROTOCOL_V11.md` … `PROTOCOL_V14.md`, `RUN_PLAN_V10.md`, `PLAN_V14.md` | Protocol đã khoá trước khi chạy, kế hoạch |
| `qlab_docs/RESULTS_V10.md` … `RESULTS_V14.md` | Bảng kết quả do script `qlab/analyze*.py` sinh ra. Không sửa tay |
| `qlab_docs/KV_SD_MECHANISM.md` | Cơ chế sigma-delta KV |
| `qlab_docs/LESSONS_LEARNED.md` | Chỉ còn bảng chuyển ID. Nội dung đã chuyển sang `experience_faults/` và `experience_good/` |
| `qlab/qlab.py`, `qlab/jobs.py`, `qlab/speed.py`, `qlab/tier_slim.py` | Thư viện lượng tử hoá, các loại job, kernel Triton tier |
| `qlab/orchestrate.py` | Bộ điều phối Kaggle: vòng RTX↔L4, guard GPU, phân loại lỗi, lấp đầy tài khoản |
| `qlab/release.py`, `qlab/build_jobs.py` | Đóng băng release đã test, rồi dựng kernel từ release |
| `qlab/make_plan*.py`, `qlab/plan*.json` | Danh sách job theo từng phiên bản |
| `qlab/test_*.py` | Test. `test_orchestrate_policy.py` không cần torch; các test khác cần torch và transformers |
| `analysis/` | Chẩn đoán (SMOL_DIAGNOSIS, V11_AUDIT, ZS_CHECK, THEORY_V14_EXPLORATORY) và script đi kèm |
| `results/<job id>/` | Dữ liệu thô của khoảng 280 job (log, json, meta) |
| `results_v1*.json`, `results_tables.json` | Bảng số tổng hợp do analyze sinh ra |

Chạy orchestrator: `QLAB_ACCOUNTS=<file tài khoản ngoài repo> QLAB_ACCOUNT_RULES=<account_rules.json> QLAB_SRC_DIR=qlab/release python qlab/orchestrate.py`. Biến tuỳ chỉnh: `QLAB_TIER_TRIES` (5), `QLAB_QUEUE_TIMEOUT` (900 s), `QLAB_MAX_GPU_PER_ACC` (2), `QLAB_MAX_CPU_PER_ACC` (5). Đánh dấu `t4_ok: true` cho job chạy được trên T4 ×2.

## 2. Dòng qlab V15–V16 (mới nhất, 10–11/12/2026): ước lượng Fisher bền vững (seqnorm)

| Đường dẫn | Nội dung |
|---|---|
| `qlab_docs/HANDOFF_V16.md` | Chuyển giao: trạng thái, hạ tầng, lệnh chạy, việc tiếp (V17) |
| `qlab_docs/REPORT_V15_V16.md` | Báo cáo đầy đủ: giả thuyết, kết quả, suy luận, đánh giá NeurIPS |
| `qlab_docs/PROTOCOL_V15.md`, `DIRECTIONS_V16.md` | Giả thuyết đăng ký V15; 27 hướng V16 + bảng kết luận §7 |
| `qlab_docs/RESULTS_V15.md`, `RESULTS_V16.md` | Bảng số do `qlab/analyze_v15.py`, `analyze_v16.py` sinh |
| `qlab/make_plan_v15.py`, `make_plan_v16.py`, `plan_v1[56].json` | Plan job |
| `qlab/test_v15.py`, `test_v16.py` | Test (release.py chạy hết) |
| `qlab/ops/` | `start_orch.sh`, `account_rules.anon.json`, `assets.anon.json` (đã ẩn danh accNN; token chỉ qua biến môi trường `QLAB_ACC_ENV`) |
| `results/v15-*`, `results/v16*` | Dữ liệu thô 128 job V16 (gồm V15) |

## Kết quả đã rút gọn
Đọc `../positive_findings/` và `../negative_findings/` trước. Chỉ mở file kết quả thô khi cần kiểm số.
