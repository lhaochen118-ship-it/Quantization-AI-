# Kết quả dương — Handoff V9.0: Bước 1–5 (pilot, CPU diagnostics)

> Định dạng: [`README.md`](README.md). Tổng: 6 mục.

> Handoff V9.0 (trạng thái nguồn V8.6, 07/12/2026) chỉ có CPU diagnostics trên toy (MLP digits, policy synthetic, FFN ngẫu nhiên, codebook 4 bit); không có LLM/GPU run, 0 GPU-hours, Bước 5 BLOCKED.
> Phần dương đều là tín hiệu cơ chế trên toy, độ tin cậy thấp: block reconstruction cho FFN có cổng (AF01), hoán vị codeword (AC01), local granularity Pareto-dominate global, vector pair residual cải thiện fit proxy, SEA thắng ở 1 seed.

### AF01 — Chọn clipping chung (block reconstruction / product) cho cặp W_gate/W_up giảm MSE đầu ra so với chọn độc lập, mạnh hơn khi hai nhánh tương quan
- **Bằng chứng:** FFN có cổng ngẫu nhiên (W_gate/W_up 64×32, W_down 32×64), 1536 activation Gaussian (1 channel ×3), cal 512 / dev 1024, RTN symmetric W3/W4 per row, 7 clipping/nhánh, 1960 config, 10 seed. Cải thiện trung bình 1−MSE/MSE_independent: block 1.94% / 8.65% (W3, rho 0 / 0.8), 2.56% / 4.48% (W4); product 1.22% / 6.56% (W3), 2.06% / 4.16% (W4). Block thắng 9/10 seed ở W3 rho 0.8. Rerun CSV SHA256 trùng.
- **Độ tin cậy:** thấp (synthetic, không mạng đã train, không task accuracy, seed dùng chung giữa điều kiện, không cùng walltime).
- **Hàm ý:** AF01 giữ ở mức chẩn đoán cơ chế một phần; cần LLM thật trước khi claim.
- **Nguồn:** `handoff/Quantization_AI_Full_Handoff_Phases_1-5_V9.0/COMPLETE_SOURCE_ARCHIVE_V8.6/outputs/step_05/round6/05G_Research_Hypotheses_Round6.md` §1; `.../round6/diagnostic.log`

### AC01 — Hoán vị gán codeword 4 bit giảm mạnh méo dạng kỳ vọng dưới kênh lỗi bit không đều
- **Bằng chứng:** codebook 16 mức đều trong [−1,1], simulated annealing 5 seed × 20,000 swap: center_heavy_MSB 9.760e-05 (natural binary) → 1.073e-05 (optimized mean), giảm 89.0% (Gray 4.791e-05); skewed_LSB 1.707e-05 → 1.261e-05, giảm 26.1%.
- **Độ tin cậy:** thấp (toy objective, không LLM/phần cứng, kênh lỗi giả định).
- **Hàm ý:** động lực cho AC01; cần kênh lỗi đo thật, parser format packed và chi phí decode.
- **Nguồn:** `.../COMPLETE_SOURCE_ARCHIVE_V8.6/outputs/step_05/round5/05F_Research_Hypotheses_Round5.md` §3; `.../round5/toy_codeword_mapping_diagnostic.csv`

### I04-05 — PGRE: kế hoạch local (chọn bằng cal NLL) thắng global granularity ở đa số dòng dưới cùng giới hạn byte, đặc biệt với residual MLP
- **Bằng chứng:** 6 MLP digits (plain/residual, seed 11/23/37), 768 cấu hình, 3 cap byte (36,136 / 39,208 / 40,744): local thắng 12/18 dòng; residual 9/9 (mean G−L +0.002479 nats/example). Reanalysis round 3: 13/18 local cal-selected Pareto-dominate global trên dev; dev oracle có local dominator ở 17/18 (post-hoc).
- **Độ tin cậy:** thấp (toy digits, 0/18 khớp byte chính xác, dòng tương quan, không CI; F05-D2).
- **Hàm ý:** chỉ là tín hiệu; cần GPTQ/BALANCER và parity byte thực trên LLM.
- **Nguồn:** `.../outputs/step_05/05_Exploratory_Experiments.md` §04; `.../step_05/preliminary_findings.md` F05-D2; `.../step_05/round3/05D_Research_Hypotheses_Round3.md` §1

### I04-01 — CNRG: vector pair residual cải thiện fit dự đoán NLL của plan
- **Bằng chứng:** 20 triple/model, 6 model: mean cal-plan RMSE 0.00027026 (vector_additive) → 0.00017734 (vector_pair), ~34.4%, cải thiện 5/6 model (residual seed 11 tệ hơn 18.3%). (Phần âm: không cải thiện allocation — xem negative.)
- **Độ tin cậy:** thấp (1 anchor, 8 cặp ngẫu nhiên, không phải CNRG đầy đủ; F05-D3).
- **Hàm ý:** fit proxy tốt hơn không đủ làm bằng chứng; chỉ giữ như chẩn đoán.
- **Nguồn:** `.../step_05/05_Exploratory_Experiments.md` §05; `.../step_05/preliminary_findings.md` F05-D3

### I04-13 — SEA-PTQ: signed utility thắng unsigned ở seed 11
- **Bằng chứng:** policy synthetic 4 action, 16 cấu hình W3G32 cùng 17,680 bytes; seed 11 signed 81.50% vs unsigned 78.50% (+3.00 pp, bootstrap 95% chưa hiệu chỉnh [0.875, 5.00]), vs flip +2.00 pp, vs control mạnh nhất +1.875 pp. Mean signed 80.04% vs flip 79.79%, unsigned 79.33%. (Phần âm ở seed 23/37 — xem negative.)
- **Độ tin cậy:** thấp (1/3 seed, toy utility biết chính xác, demo nhiễu 20% có thể làm flip có lợi phổ biến bất thường; F05-D1).
- **Hàm ý:** không đủ để loại hay xác nhận giả thuyết LLM.
- **Nguồn:** `.../step_05/05_Exploratory_Experiments.md` §03; `.../step_05/preliminary_findings.md` F05-D1; `.../step_05/hypothesis_validation.csv`

### V9-R4 — Tỉ lệ nâng cấp gây hại phụ thuộc mạnh vào kiến trúc, loại nâng cấp và vị trí layer
- **Bằng chứng:** reanalysis 1,152 edge/kiến trúc (ngưỡng dev_gain < −1e-4): dev-harm 31.9% plain vs 41.1% residual; plain (8,32) 48.6%, residual (4,16) 49.0%; residual layer 0: 100% edge gây hại, plain layer 3: 66.7%, plain layer 5: 8.3%. Plain squares 33.6–39.2% complementarity, 44.9–54.6% substitution; residual thấp hơn nhiều. Tổng 2,304 edge: 842 (36.55%) tăng dev NLL, 550 (23.87%) đảo dấu cal/dev.
- **Độ tin cậy:** thấp (mô tả, 6 mạng liên quan, ngưỡng chọn sau khi có dữ liệu, không p-value).
- **Hàm ý:** động lực cho nghiên cứu lượng tử theo kiến trúc; không chuyển tỉ lệ toy sang Transformer.
- **Nguồn:** `.../step_05/round4/reanalysis_existing_cpu.md`; `.../step_05/round3/05D_Research_Hypotheses_Round3.md` §1; `.../round3/reanalysis_stdout.txt`
