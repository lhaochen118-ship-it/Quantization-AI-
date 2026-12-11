# Phần IX. Sổ tay thực thi cho AI agent

## IX.1 Đọc trước khi làm bất cứ việc gì (theo thứ tự)

1. `CLAUDE.md` của nhánh `gpu-tier-quant`. Hai quy tắc không được vi phạm:
   - token Kaggle không bao giờ ghi vào file, repo hay memory;
   - hỏi chủ dự án trước khi đổi hướng, mở PR hoặc xoá dữ liệu.
2. Tài liệu này: Phần 0, VI, IX.
3. `experiments/qlab_docs/HANDOFF.md` (nhánh GPU): §0–1 phương pháp, §11 chi phí, §15 trạng thái code.
4. `positive_findings/tier_quant_V10_V14.md` và `negative_findings/tier_quant_V10_V14.md`.
5. `hmm_experience/`: quy tắc vận hành Kaggle và phương pháp.
6. Các protocol `PROTOCOL_V11..V14.md`, làm mẫu để viết V15.

## IX.2 Quy tắc bất biến

- **R1. Không ghi đè dữ liệu lịch sử.** Mọi kết quả mới vào `results/v15-*`. Mọi tài liệu mới có phiên bản.
- **R2. Khoá protocol trước khi chạy** (commit + timestamp). Chạy xong mới viết RESULTS, và RESULTS được sinh bởi script `analyze_v15.py`, không sửa tay.
- **R3. Ghi mọi kết quả**, kể cả null và âm, vào `negative_findings/` hoặc `positive_findings/`, có mã ID mới (TQ-V15-…).
- **R4. Không claim tốc độ** nếu không có kernel thật đo được.
- **R5. Không thay mô hình, dữ liệu hay baseline âm thầm.** Thiếu thì ghi BLOCKED.
- **R6. Không mở PR, không merge nhánh, không xoá file** khi chưa có phê duyệt của chủ dự án.
- **R7. Repo public.** Không đưa dữ liệu nhạy cảm hay thông tin tài khoản vào repo. Tên tài khoản Kaggle chỉ nằm trong file ngoài repo (`QLAB_ACCOUNTS`).
- **R8. Kiểm tra "quá tốt"** trước khi ghi một kết quả dương lớn.

## IX.3 Thứ tự làm việc và song song hoá

| Tuần | Làn A (tài khoản RTX lớn) | Làn B (L4/T4) | Làn C (CPU, agent) | Cổng |
|---|---|---|---|---|
| 1 | E00 → E17 → E02 (70B) | E04 (≤ 8B), E19 | E03 pha CPU; E06 pha CPU; viết PROTOCOL_V15_P1 (E01), P5 (E20) | — |
| 2 | E01 (8B) | E01 (3B/4B), E11 | Cài `alloc_mode` cho E20; analyze_v15 | K1 |
| 3 | E20(a) | E20(a) (3B), E03 pha GPU | Cài backend mạnh (E20(b)); viết P2/P3 | K2(a), quyết định khung (D-005, chờ chủ dự án) |
| 4–5 | E05, E06 | E07 (sinh trace FP16 trước) | `probes/mcc.py`, `tasks/synth_chain.py` | — |
| 6–8 | E07 (R1-Distill dài), E20(b) | E08, E09 | Phân tích, hình F1–F3 | K3, K4, K5 |
| 9–12 | E12 (ngữ cảnh dài), E15 | E10, E18 pha 1 | Viết bài v0 | K6, K7 |
| 13–16 | P3 có điều kiện (E14, E16, E13, E22) | E21, E18 pha 2 | Bài v1, review nội bộ | — |

**Song song hoá theo tài khoản.**

- Mỗi job độc lập và chạy trọn trong một phiên ≤ 12 giờ. Không có phụ thuộc phân tán giữa tài khoản.
- Dùng hàng đợi động của `orchestrate.py` (vòng RTX ↔ L4, guard GPU, phân loại lỗi).
- Job 70B chỉ chạy trên RTX 96 GB.

## IX.4 Module và file cần tạo hoặc sửa (trên nhánh làm việc, tách từ `gpu-tier-quant`)

| File | Việc | Thí nghiệm |
|---|---|---|
| `experiments/qlab/jobs.py` | Thêm `alloc_mode ∈ {fisher, random, shuffled, module, oracle, figflex, baq, radio, claq, owq, mixllm, margin}` vào `job_wq` (đổi trọng số trước `lagrangian_alloc`); `sink_protect`; tập bit 𝓑 tuỳ chọn ({2..6}) | E01, E03, E06, E14, E20 |
| `experiments/qlab/qlab.py` | `output_fisher(..., token_mask=...)` cho mask sink; tích luỹ `s_rc` theo khối | E04, E06 |
| `experiments/qlab/tier_slim.py` | Chế độ `auto` (chọn trục theo var α / var β) | E05 |
| `experiments/qlab/diag_kfac.py` (mới) | Port từ Phụ lục E (`kfac_sep.py`, `kfac_tok.py`) | E04 |
| `experiments/qlab/probes/mcc.py` (mới) | Hook biên (logit, attention top-2, gate sign, router) + coupled sampling | E08, E09 |
| `experiments/qlab/tasks/synth_chain.py`, `tasks/niah_distract.py` (mới) | Tác vụ tổng hợp có seed 101/202/303 | E10, E12 |
| `experiments/qlab/kv2.py` (mới) | Port `ktail.py` + `vns.py` (Phụ lục E), 10 quantizer K/V | E11, E12 |
| `experiments/qlab/speed.py` | Kernel GEMM tier, M ≥ 8 | E15 |
| `experiments/qlab/analyze_v15.py` (mới) | Thống kê theo §VI.1, sinh `RESULTS_V15_*.md` | Tất cả |
| `experiments/qlab_docs/PROTOCOL_V15_P1..P6.md` (mới) | Protocol khoá | Tất cả |
| `experiments/qlab/test_*.py` | Test cho mọi `alloc_mode` (ledger khớp, khả thi, tất định) | Tất cả |

## IX.5 Quy trình chạy (nhắc lại từ README của nhánh GPU)

```bash
# 1) đóng băng release đã test
python experiments/qlab/release.py
# 2) dựng kernel/job
python experiments/qlab/build_jobs.py --plan experiments/qlab/plan_v15.json
# 3) điều phối (tài khoản ở file NGOÀI repo)
QLAB_ACCOUNTS=<file ngoài repo> QLAB_ACCOUNT_RULES=<account_rules.json> QLAB_SRC_DIR=qlab/release \
  python experiments/qlab/orchestrate.py
# 4) phân tích
python experiments/qlab/analyze_v15.py --family P1
```

Các biến tuỳ chỉnh và giá trị mặc định: `QLAB_TIER_TRIES` (5), `QLAB_QUEUE_TIMEOUT` (900 s), `QLAB_MAX_GPU_PER_ACC` (2), `QLAB_MAX_CPU_PER_ACC` (5).

## IX.6 Luật quyết định

| Tình huống | Hành động |
|---|---|
| Cổng K1–K7 đạt hoặc không đạt | Theo bảng §VI.4. Ghi D-mục vào `state/decision_log.md` ở trạng thái "Chờ người dùng" nếu là đổi hướng |
| Job lỗi | Phân loại theo `orchestrate.py` (OOM / quota / mạng / code). OOM 70B: tăng `reserve_gb`, giảm `n_resident`. Lỗi code: dừng họ job, sửa, chạy lại test |
| Kết quả "quá tốt" (> 50% so với baseline mạnh) | Tái lập (seed khác + mô hình khác) trước khi ghi |
| Kết quả mâu thuẫn giữa WikiText và C4 | Báo cáo cả hai. Không chọn bộ có lợi |
| Prior art mới xuất hiện (watch query 2 tuần/lần) | Ghi vào Phần III (phiên bản mới). Nếu phủ claim thì báo chủ dự án |

## IX.7 Cập nhật kho tri thức

Sau mỗi họ thí nghiệm:

1. `RESULTS_V15_*.md` (script sinh).
2. Thêm mục vào `positive_findings/` hoặc `negative_findings/`, có bằng chứng và đường dẫn job.
3. Thêm dòng vào `state/decision_log.md` nếu có quyết định.
4. Cập nhật `state/STATUS.md` bằng một phiên bản mới (không xoá phiên bản cũ).
5. Chạy lại `state/watch_queries.md` mỗi 2 tuần.

## IX.8 Mẫu bàn giao (cuối mỗi phiên)

```markdown
## Handoff <ngày> — phiên <id>
- Completed: <job ids + kết quả một dòng mỗi job, nhãn bằng chứng>
- Blocked: <job + lý do + cần gì>
- Gates: <K? trạng thái>
- GPU-h dùng: <thực> / còn lại theo tài khoản (không ghi tên tài khoản)
- Next exact action: <một lệnh hoặc một file cụ thể>
- Files changed: <danh sách>
```

## IX.9 Mười hành động ngay (agent bắt đầu từ đây)

1. Tách nhánh làm việc từ `origin/gpu-tier-quant`. **Không** làm trên `main`.
2. Chạy toàn bộ `test_*.py`; ghi phiên bản thư viện.
3. E00: tái lập một ô V14.
4. Viết và commit `PROTOCOL_V15_P1.md` (E01) và `PROTOCOL_V15_P5.md` (E20) **trước** khi chạy.
5. Cài `alloc_mode` (random, shuffled, module, oracle), kèm test ledger.
6. E17 (Fisher sau AWQ, rotation 70B) trên 8B trước.
7. E03 pha CPU trên `dr_curves.pt` đã lưu: dự báo luật hoà vốn, rồi khoá dự báo.
8. Port `kfac_sep.py`/`kfac_tok.py` thành `diag_kfac`; chạy E04 trên Llama-3-8B và Qwen3-4B.
9. Xếp hàng E01 (8B, 3B, 4B × 2 ô × 5 chế độ × 3 seed) và E02 (70B seed 1, 2).
10. Báo cáo cổng K1 cho chủ dự án ngay khi E01 xong.

## IX.10 Không được làm

- Không chạy FORQ, sigma-delta K hay on-policy calibration tổng quát như hướng chính.
- Không chạy TV-NS (V cache) ngoài phạm vi một ô trong E11 (Phần X).
- Không claim SOTA 2 bit.
- Không so "bit" mà bỏ metadata.
- Không gộp NLL giữa các tokenizer khác nhau.
- Không đưa token, tên tài khoản hay đường dẫn cá nhân vào repo.
