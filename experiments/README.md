# experiments/ — code, tài liệu và kết quả thực nghiệm

Ba dòng thực nghiệm. Quy tắc chạy chung: [`../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`](../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md).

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

## 2. Hướng B: vector search query-aware (hướng chính, chỉ CPU)

`vector_search/`: thư viện `qvs/` (core, methods), `tests/`, `run_e1*.py`, `kaggle/` (dựng và đẩy kernel; bảng kernel ở `kaggle/MANIFEST.md`, metadata gốc ở `kaggle/pushed/`), `results/` (E1 T2I). Chi tiết: `../handoff/HANDOFF_WORK.md` §4, §6.

## 3. Hướng C: Tiered Waterfilling → c_Q (hướng phụ, CPU)

`direction_c/`: `cq.py` (GPTQ fp64, RTN, phổ, Tiered GPTQ, E1–E4), `test_cq.py`, `launch.py` (build/push/status/pull, token qua env `KG_<account>`), `jobs_w1..w4.json`, `analyze.py` → `report.md`, `HANDOFF_C.md`.

## Kết quả đã rút gọn
Đọc `../positive_findings/` và `../negative_findings/` trước. Chỉ mở file kết quả thô khi cần kiểm số.
