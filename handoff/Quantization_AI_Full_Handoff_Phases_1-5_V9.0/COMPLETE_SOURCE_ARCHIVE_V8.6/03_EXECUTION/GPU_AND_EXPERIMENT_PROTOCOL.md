# GPU & experiment protocol

## 1. Ngân sách đã điều chỉnh (GPU-hours)

| Week | Baseline | Screening | Discovery | Method | Optimize | Final validation | Review/repro | Reserve | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 180 | 360 | 120 | 60 | 0 | 0 | 0 | 180 | 900 |
| 2 | 0 | 0 | 180 | 300 | 240 | 0 | 0 | 180 | 900 |
| 3 | 0 | 0 | 0 | 0 | 0 | 540 | 180 | 180 | 900 |
| Total | 180 | 360 | 300 | 360 | 240 | 540 | 180 | 540 | 2700 |

Mỗi acc 30h/tuần, không giả định quota rollover. So với bảng phân bổ trước, chuyển 180h optimization sang validation/review để tránh tối ưu sau ngày 14; tuần 1–2 tổng vẫn 720h main. Đây là ceiling, không phải cam kết dùng hết.

| Tuần | Account groups (mỗi acc tối đa 30h) |
|---|---|
| 1 | 01–06 baseline; 07–10 A, 11–14 B, 15–18 C (120h mỗi track); 19–22 discovery (120h); 23–24 prototype (60h); 25–30 reserve |
| 2 | 01–06 discovery; 07–16 method; 17–24 optimization; 25–30 reserve |
| 3 | 01–18 final validation (bao gồm baselines, ablation, profiling); 19–24 review/repro; 25–30 reserve |

Thay đổi nhóm linh hoạt theo findings; không vượt quota. Nếu quota reset không khớp tuần sprint, dùng quota còn lại thật thay vì 900 giả định. Không thực hiện multi-account orchestration nếu trái điều khoản. Ưu tiên independent single-GPU jobs. Dùng checkpoint cho job dài; không lưu credentials. Tài nguyên 96GB chỉ là capacity, chưa xác minh GPU exact SKU, CUDA version, supported FP4/FP8, network/cache hay runtime.

## 2. Job admission và successive elimination

1. Có hypothesis ID, research claim, intervention, control, metric, dự báo và điều kiện kill. Ghi cost cap và tài khoản dự kiến trước chạy.
2. Kiểm tra trùng config/commit/model/dataset seed; smoke test 5–15 phút, numerical sanity và OOM check.
3. Toy 15–30 phút, pilot 0.5–2h, development 2–6h, large validation 4–12h, final 6–24h. Đây là time caps sơ bộ, thay bằng đo thực tế ngày 1. Job dài phải checkpoint/resume.
4. Chạy tier nhỏ trước, chỉ scale khi evidence có giá trị. Không yêu cầu thắng baseline nhỏ nếu purpose là falsify scientific mechanism. Không chạy grid search toàn bộ bit × model × context × task.
5. Ghi raw logs bất biến; nếu fail lưu exit code, stderr, GPU time, reason. Không rerun vô lý, không lọc kết quả xấu.
6. Sau batch: SUPPORT/REFUTE/INCONCLUSIVE, effect size/uncertainty, confounders, next decision KILL/REVISE/SCALE. Agent Principal duyệt thay đổi ngân sách.

## 3. Fair comparison

- Cùng target tensors (weight/activation/KV/state), actual bit format, group size, scale/zero-point overhead, residual buffer, unquantized layers, model revision. Effective bpw = actual bytes × 8 / parameter count nếu weight-only; state/cache báo riêng và total runtime memory.
- BF16/FP16 reference, RTN hoặc uniform sanity, 3–6 closest methods. Official code pinned, reproduction discrepancy báo riêng; không trộn author-reported vs reproduced numbers.
- Cùng calibration data, số token, calibration cost và evaluation budget; nếu khác, báo trade-off rõ. Calibration/development/final test tách biệt. Freeze ngày 14; nếu sửa method dựa trên final test, cần held-out test mới và ghi decision.
- Paired prompts, seed, generation params, chat templates, max tokens, stop conditions, sampling/truncation/repetition accounting; report coverage và missing outputs.
- Accuracy/NLL/task success: effect size, paired bootstrap CI theo đơn vị độc lập phù hợp; nhiều seeds nếu stochastic; không xem token correlated là independent samples. Predefine primary metrics và correction nếu nhiều comparisons.
- Fake quantization chỉ mô phỏng accuracy. Real quant đo serialized bytes, peak allocated/reserved GPU memory, prefill/decode, TTFT, TPOT, tokens/s, P50/P95 latency; warmup, synchronize, batch/context/concurrency, repeat count, kernel/backend/version, identical workload. Không kết luận speedup từ bitwidth lý thuyết. Energy chỉ khi instrument.
- Theory: ghi assumptions, finite perturbation remainder, fixed-input vs free-running, counterexample, kiểm tra dự báo held-out. Không gọi algebra thông thường là theorem novel.

## 4. Gate & pivot

Ngày 3: shortlist 3 tracks, closest-work audit. Ngày 5: ít nhất hai checkpoint hoặc nhóm dữ liệu độc lập hỗ trợ signal, có controls, gap và feasibility. Ngày 7–8: core mechanism/prototype. Ngày 11: generalization. Ngày 14: freeze method, protocols, baseline list. Ngày 21: claim-evidence audit, reproducibility và limitations. Nếu không qua gate, giữ kết quả âm tính, revise/pivot một lần có cơ sở, hoặc chuyển analysis/proposal trung thực. Không ép kết quả dương tính.

## 5. Minimum run record

Dùng `04_TEMPLATES/experiment_registry.csv` và `experiment_config.json`. Lưu experiment_id, hypothesis_id, model revision, dataset revision/split, calibration hashes, code commit, environment, seed, dtype/quant format, backend, GPU SKU, expected vs actual GPU-hours, metrics và raw artifact path. Registry là source of truth; các bảng trong paper được sinh từ dữ liệu, không nhập tay.
