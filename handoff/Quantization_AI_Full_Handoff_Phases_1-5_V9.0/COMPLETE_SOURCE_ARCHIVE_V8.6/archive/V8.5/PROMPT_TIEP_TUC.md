# PROMPT — Resume Step 5 from V8.4 (not Step 6)

Hãy đọc README_CHUYEN_GIAO.md, PROMPT_TIEP_TUC.md, HO_SO_CHUYEN_GIAO.md, 05_STATE và toàn bộ `outputs/step_05/round4/`. Tiếp nhận toàn bộ Bước 1–5, bao gồm 34 ý tưởng Step4, 80+48+42 giả thuyết trước và 42 giả thuyết U01–Z07 mới.

Tiếp tục Bước 5 — Exploratory Experiments, nhưng KHÔNG chạy tất cả hypothesis. Trước hết kiểm tra GPU/provider/SKU/quota/concurrency/license/model/tokenizer/dataset/code revisions theo `remote_admission.md`; pin hashes; tái lập dense và RTN smoke; audit closest baselines và source code.

Giữ nguyên original M04-03/M04-02/M04-01 pilots và V7 caps 12h → 36h → 72h/candidate theo gates. Không tự thêm candidate mới vào GPU schedule: RPC-Q, PKR-PTQ, CCS-PTQ và RAG-QB là design-only; cần scope amendment được user chấp thuận trước khi cấp compute. Reuse traces/packed artifacts; ưu tiên U06 offline, rồi những test có giá trị thông tin cao nhất khi đủ admission.

Preregister hypothesis, intervention, comparator, primary metric, effect threshold, statistical unit, CI, multiple-comparison policy, cost cap và kill criterion. Không dùng final test. Không bịa LLM/GPU results. Ghi rõ SUPPORT/REFUTE/INCONCLUSIVE/BLOCKED.

Cập nhật raw logs, registry, GPU ledger, findings, failures, source audit và report; đóng gói cumulative ZIP. Không chọn main/backup, không chuyển Step6.


## Current handoff delta — V8.5 / 2026-12-07
Continue from `outputs/step_05/round5/README.md` and `05F_Research_Hypotheses_Round5.pdf`. This round is design-only: 35 hypotheses (AA–AE), five proposed methods, 12 priority tests, 22 source records. No new GPU-hours or LLM pilots. Keep Step 5 BLOCKED until remote admission and original M04 gates are satisfied. Do not start Step 6. New Round5 candidates require separate scope/budget approval; do not silently replace M04-03/M04-02/M04-01.
