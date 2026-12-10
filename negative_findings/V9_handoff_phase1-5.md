# Kết quả âm / null — Handoff V9.0: Bước 1–5 (pilot, CPU diagnostics)

> Định dạng: [`README.md`](README.md). Tổng: 7 mục.

> Handoff V9.0 (V8.6): không có finding LLM nào được xác nhận; ba giả thuyết pilot (SEA-PTQ I04-13, PGRE I04-05, CNRG I04-01) đều UNTESTED/BLOCKED trên LLM, CPU diagnostics cho kết quả mixed / inconclusive / negative-for-proxy.
> Các phần âm khác: product-only objective (AF01) thua block reconstruction, hoán vị codeword không lợi dưới kênh iid, greedy bằng exact oracle (không cần ưu tiên search phức tạp).

### V9-GATE — Bước 5 BLOCKED: không có LLM/GPU run, không finding LLM, không gate nào PASS
- **Bằng chứng:** 0 GPU-hours; torch 2.10.0+cpu, cuda không có; DNS tới Hugging Face/GitHub lỗi. Bước 1–4 CONDITIONAL, Bước 5 BLOCKED, Bước 6–12 NOT_STARTED; không chọn main/backup; caps 12→36→72h chưa mở (D014, D015).
- **Độ tin cậy:** cao (trạng thái ghi nhất quán ở RESEARCH_STATUS, decision_log, AUDIT_REPORT).
- **Hàm ý:** mọi kết quả V9 chỉ là chẩn đoán CPU, không dùng để xác nhận hay bác bỏ hiệu quả trên Qwen/Llama.
- **Nguồn:** `handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/COMPLETE_SOURCE_ARCHIVE_V8.6/05_STATE/RESEARCH_STATUS.md`; `.../05_STATE/decision_log.md` D014–D015; `handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/AUDIT_REPORT_COMPLETENESS_V9.0.md`; `.../outputs/step_05/05_Exploratory_Experiments.md` §01

### I04-13 — SEA-PTQ: signed utility không có lợi thế bền vững qua seed (MIXED)
- **Bằng chứng:** signed vs unsigned −0.875 pp ở seed 23 (CI [−2.50, 1.00]), 0 pp ở seed 37 (cùng plan); vs flip −1.25 pp (23), 0 pp (37); seed 23 tệ hơn KL/flip (81.75%) với signed 80.50%. Chỉ seed 11 dương (+3.00 pp).
- **Độ tin cậy:** thấp (toy synthetic, 3 seed, bootstrap chưa hiệu chỉnh).
- **Hàm ý:** không promote SEA; LLM gate (≥ 200 branch, sign AUPRC, OnPTQ/FragCal-DC/DPQ/GPTQ) vẫn BLOCKED_NOT_RUN.
- **Nguồn:** `.../step_05/preliminary_findings.md` F05-D1; `.../step_05/hypothesis_validation.csv`; `.../step_05/failed_experiments.md` D05-SEA

### I04-05 — PGRE: giảm regret chỉ ~2.38%, dưới mục tiêu 15%; global thắng ở plain MLP (INCONCLUSIVE)
- **Bằng chứng:** chọn global/local bằng cal NLL: mean regret 0.003982 → 0.003888 (~2.38%); global thắng 6/9 dòng plain (mean G−L −0.001871 nats/example); 0/18 khớp byte chính xác; luật crossover 3 đặc trưng, GPTQ, rank control chưa chạy.
- **Độ tin cậy:** thấp (dòng tương quan, cùng dataset).
- **Hàm ý:** không promote PGRE; không mâu thuẫn N303 trên LLM.
- **Nguồn:** `.../step_05/preliminary_findings.md` F05-D2; `.../step_05/05_Exploratory_Experiments.md` §04; `.../step_05/failed_experiments.md` D05-PGRE

### I04-01 — CNRG: fit proxy tốt hơn không cải thiện chọn allocation (NEGATIVE_FOR_THIS_PROXY_SELECTION)
- **Bằng chứng:** vector_additive, vector_pair, loss_pair cho cùng dev regret 0.00392606 ở mọi run; direct search 15 query 0.00375814 (tốt hơn ở 1 run, hoà 5 run).
- **Độ tin cậy:** thấp (1 anchor, cặp ngẫu nhiên, không phải CNRG đầy đủ).
- **Hàm ý:** cải thiện RMSE proxy không phải bằng chứng lợi ích allocation; không promote CNRG dựa trên RMSE.
- **Nguồn:** `.../step_05/preliminary_findings.md` F05-D3; `.../step_05/05_Exploratory_Experiments.md` §05; `.../step_05/hypothesis_validation.csv`

### AF01 — Objective "product-only" không có lý do làm phương pháp mới: block reconstruction thắng ở cả 4 ô
- **Bằng chứng:** cải thiện trung bình block vs product: 1.94% vs 1.22% (W3 rho 0), 8.65% vs 6.56% (W3 rho 0.8), 2.56% vs 2.06% (W4 rho 0), 4.48% vs 4.16% (W4 rho 0.8); ở rho 0 product chỉ thắng 2–3/10 seed (còn lại hoà/thua).
- **Độ tin cậy:** thấp (synthetic).
- **Hàm ý:** không claim product-only so với block reconstruction thông thường.
- **Nguồn:** `.../step_05/round6/05G_Research_Hypotheses_Round6.md` §1; `.../05_STATE/decision_log.md`

### AC01 — Hoán vị codeword không có lợi dưới kênh lỗi iid đều; Gray coding không tối ưu phổ quát
- **Bằng chứng:** uniform_iid: natural binary 1.511e-05 = optimized 1.511e-05 (giảm 0.0%); Gray 1.991e-05 còn tệ hơn natural binary.
- **Độ tin cậy:** thấp (toy).
- **Hàm ý:** lợi ích phụ thuộc kênh lỗi; phải đo kênh lỗi thật trước khi đầu tư.
- **Nguồn:** `.../step_05/round5/05F_Research_Hypotheses_Round5.md` §3; `.../round5/toy_codeword_mapping_diagnostic.csv`

### V9-R3 — Greedy replay đạt đúng exact cal oracle: không cần ưu tiên độ phức tạp search
- **Bằng chứng:** 36 trường hợp (cardinality 2/3/4 mỗi cube): cal regret trung bình 0 (0 trường hợp > 1e-4), dev regret 0.0024809608 như nhau cho greedy và cal oracle; tính non-monotone/non-submodular không làm greedy thất bại.
- **Độ tin cậy:** thấp (toy digits, không equal-query, chỉ tập con cố định cardinality).
- **Hàm ý:** negative result đối với việc ưu tiên search phức tạp trong phạm vi dữ liệu cũ.
- **Nguồn:** `.../step_05/round3/05D_Research_Hypotheses_Round3.md` §1; `.../round3/reanalysis_stdout.txt`
