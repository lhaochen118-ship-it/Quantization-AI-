# Quantization AI — Master Plan 21 ngày

**Phiên bản V3 | 05/12/2026 | Research sprint hướng NeurIPS 2027**

## 1. Đích đến và chiến lược

Mục tiêu trong 21 ngày: bản thảo nghiên cứu tiếng Anh theo chuẩn NeurIPS, thuật toán hoặc phát hiện khoa học nguyên bản (nếu được kiểm chứng), code tái lập, báo cáo kết quả, proposal 5–8 trang và slide cho giáo sư. Tuần 4 dành cho dự phòng, kiểm chứng và chỉnh sửa. Không có bảo đảm acceptance; deadline hội nghị 2027 chưa được xác nhận. Chưa có kết quả thực nghiệm ở thời điểm bàn giao.

Kết hợp literature-driven, problem-driven, mechanism-driven và engineering-driven research. Ưu tiên hiểu cơ chế sai số và bài toán thực tế, phát triển phương pháp từ evidence thay vì cố chứng minh một ý tưởng chọn trước. Tận dụng official code, nghiên cứu song song, successive elimination, viết paper từ ngày 1. Không xây GUI, framework đa năng, custom kernel nếu không cần; không full pretraining hoặc sweep khổng lồ.

## 2. Tài nguyên và giả định

30 tài khoản RTX PRO 96 GB, 30h/tuần mỗi tài khoản. Tổng lý thuyết 900 GPU-hours/tuần, 2.700/21 ngày, 3.600/4 tuần. 2.880 GB là VRAM phân tán, không phải bộ nhớ chung. 900h/tuần tương đương 5,36 GPU chạy liên tục; 30 GPU song song chỉ nếu provider cho phép. Ngày 1 xác minh GPU SKU, môi trường, quota/reset, concurrency, storage, quyền sử dụng và runtime. Không chia sẻ credentials trong tài liệu. Chi tiết ngân sách trong GPU_AND_EXPERIMENT_PROTOCOL.md.

| Tuần | Công việc | Main | Reserve | Tổng |
|---|---|---:|---:|---:|
| 1 | Baseline 180; screening 360; discovery 120; prototype 60 | 720 | 180 | 900 |
| 2 | Discovery 180; method 300; optimization 240 | 720 | 180 | 900 |
| 3 | Validation 540; reviewer/reproduction 180 | 720 | 180 | 900 |
| Tổng | | 2160 | 540 | 2700 |

Reserve không phải chỉ tiêu phải tiêu hết; hạn mức mỗi tuần không tự chuyển sang tuần sau. Các hạng mục là ngân sách tối đa dự kiến, phân lại sau mỗi gate. Infrastructure smoke test tính vào baseline.

## 3. Quy trình 12 bước và kết quả

| Bước | Ngày | Công việc cốt lõi | Đầu ra quyết định |
|---|---|---|---|
| 1. Research landscape | 1–2 | Khảo sát paper mới, Qualcomm/VinAI, official repo; xây database | Bản đồ lĩnh vực, danh mục 100–200 paper và 20–30 repo mục tiêu |
| 2. Deep technical review | 1–3 | Đọc sâu 20–30 paper, 8–12 repo, math, implementation, limitations | Technical reviews và điểm yếu cụ thể |
| 3. Gap discovery | 2–3 | Scientific, algorithmic, practical gaps; kiểm tra novelty | 15–25 gap mục tiêu và novelty matrix |
| 4. Idea generation | 2–3 | Liên ngành; 30–50 giả thuyết nếu đủ chất lượng; sàng lọc | 5–10 proposal, 3 hướng pilot |
| 5. Exploratory experiments | 3–5 | Baselines, noise injection, sensitivity, temporal, behavior, profiling | Findings, hypothesis validation, raw logs |
| 6. Direction selection | 5 | Chọn dựa trên novelty + evidence + feasibility | Một đề tài chính, một dự phòng, kế hoạch 16 ngày |
| 7. Scientific discovery | 5–8 | Mechanism, math, control, counterexample | Core insight, phạm vi đúng, proof nếu hợp lệ |
| 8. Method development | 7–11 | Prototype tối giản, 3–5 thiết kế có lý do | Thuật toán, source, complexity, prototype results |
| 9. Iterative optimization | 10–14 | Cải tiến theo failure case, cùng resource budget | Phương pháp cuối, version log, freeze |
| 10. Validation | 14–18 | Chuẩn bị ngày 14; held-out ngày 15–18; baselines, ablation, hardware | Main tables, figures, raw logs, reproducibility |
| 11. Internal review | 18–20 | Mock reviewer độc lập, bổ sung chứng cứ | Reports, rebuttal, revision log |
| 12. Release | 21 | Paper, supplementary, proposal, repository | Research package hoàn chỉnh theo evidence |

Ngày trong bảng là cửa sổ công việc nếu dùng chung workspace và được người dùng cho phép chồng lấn. Khi làm từng bước qua chat, kết thúc từng bước và cập nhật ZIP trước; có thể chuyển bước ngay trong ngày nếu hoàn thành. Không đánh đổi chất lượng chỉ để đạt số lượng giấy tờ. Output contract chi tiết ở thư mục 03_EXECUTION.

## 4. Lịch theo ngày và gate

| Ngày | Công việc ưu tiên |
|---|---|
| 1 | Setup tối giản, kiểm tra tài nguyên, literature, baseline smoke |
| 2 | Literature + technical review + gap discovery, pilot design |
| 3 | Novelty audit, chốt 3 hướng pilot và xếp hạng sơ bộ |
| 4 | Thí nghiệm khám phá, tìm đối chứng và counterexample |
| 5 | Chọn đề tài chính/dự phòng dựa trên evidence |
| 6 | Mechanism, formulation, prototype V1 |
| 7 | Prototype V2–V3, kiểm tra core insight |
| 8 | Mechanistic analysis, tối ưu thuật toán |
| 9 | So sánh objective và estimator |
| 10 | Theory, prediction, cross-model |
| 11 | Generalization gate, quyết định scale |
| 12 | Strong baseline comparison |
| 13 | Large-model validation, backend profiling |
| 14 | Freeze method/config/model/metrics và held-out protocol |
| 15 | Full-scale evaluation |
| 16 | Held-out tasks, robustness |
| 17 | Ablation, statistical analysis |
| 18 | Real inference, independent reproduction, mock review bắt đầu |
| 19 | Reviewer challenge, kiểm toán citations/claims |
| 20 | Sửa chữa, chỉ bổ sung chứng cứ quan trọng |
| 21 | Paper, code, proposal, supplementary, ZIP release |

**Gate ngày 3:** novelty sơ bộ và pilot đủ rõ; chưa bắt buộc chốt đề tài. **Gate ngày 5:** tín hiệu độc lập trên hai checkpoint hoặc nhóm dữ liệu, kiểm soát confounder, closest-work gap và khả thi. **Gate ngày 7–8:** mechanism và prototype; nếu thất bại pivot hoặc analysis paper. **Gate ngày 11:** generalization. **Gate ngày 14:** freeze; không tune trên test. **Gate ngày 21:** claim-evidence audit, reproducibility, limitations; nếu thiếu evidence xuất proposal trung thực, không bịa paper hoàn chỉnh.

Nếu triển khai ngày 05/12, tuần 1 là 05–11/12, tuần 2 12–18/12, tuần 3 19–25/12; tuần 4 26/12–01/01. Quota reset thực tế phải được xác minh; nếu bắt đầu muộn, dịch toàn bộ timeline.

## 5. Ba candidate cạnh tranh

A — Function & Geometry-Aware Quantization: ưu tiên sơ bộ vì kế thừa FPTQuant, Dissecting Quantization Error, WUSH; tìm failure của local reconstruction, cross-layer coupling và distribution sensitivity; không coi Fisher/Hessian hay rotation tự thân là novelty. B — Temporal Error Structure: recurrent-state/hybrid memory, temporal cross-term; cạnh tranh mạnh với LoReS, STEPQuant, Gramian-based methods và joint KV/state. C — Decision-Preserving Quantization: bảo toàn decision/reasoning/tool use, counterfactual calibration; đối chiếu Right On Q, uncertainty-aware calibration, critical-step QAT.

Điểm chủ quan V2: A 55/60, B 50/60, C 51/60 (không phải số đo). V1 ưu tiên temporal nhưng V2 chuyển A vì novelty overlap và feasibility. Không khóa A; có thể thay cả ba nếu review tìm hướng tốt hơn. Xem research dossier để biết 30 ý tưởng và thí nghiệm.

Tiêu chí chọn ngày 5: novelty 25%, importance 20%, evidence 20%, theory 15%, practicality 10%, feasibility 10%. Novelty/evidence là hard gate, không bù bằng điểm tổng. Giả thuyết sai hoặc đã được giải quyết thì kill; có finding mới nhưng thuật toán không thắng thì cân nhắc analysis paper.

## 6. Model, baselines, metrics

Model tier 0: synthetic/toy; tier 1: 0.8–4B; tier 2: 7–9B; tier 3: 14–32B; tier 4 chỉ khi fit và có ích. Chọn 4–6 checkpoint, 2–3 family nếu phù hợp; Qwen, Llama, Gemma, Mamba, Falcon-H1/Nemotron-H, Kimi Linear là đầu mối (xác minh checkpoint/license/compatibility). 32B BF16 weight payload ~64 GB, chưa tính activation/cache; 96GB không bảo đảm fit. Không chạy tích Descartes.

A: RTN, GPTQ, AWQ, SmoothQuant/OmniQuant (W/A khi phù hợp), QuaRot, SpinQuant, FPTQuant, WUSH, DRQ. B: uniform, error feedback, LoReS, STEPQuant, Gramian, joint KV/state; KV-only dùng KIVI/KVQuant phù hợp. C: RTN/GPTQ/AWQ, generic calibration, uncertainty/decision-aware, Right On Q nếu cùng setting. LR-QAT khi có QAT claim. Chọn 3–6 closest baseline ở cùng tensor, format, calibration và memory; không cần chạy mọi phương pháp.

Benchmark: WikiText-2/C4 NLL; MMLU hoặc MMLU-Pro; GSM8K/MATH-500; GPQA/AIME/LiveCodeBench nếu liên quan; RULER/LongBench nếu long context; BFCL nếu agent; held-out domain; FID/CLIP chỉ nếu chuyển sang diffusion. Metrics: task accuracy/Pass@1, perplexity, decision agreement, peak VRAM, actual checkpoint size/effective bits, TTFT/TPOT, throughput, latency P50/P95, calibration GPU-hours, failure/repetition/truncation. Energy chỉ claim nếu đo. Chọn metrics theo research thesis.

KPI định hướng, không phải tiêu chuẩn bắt buộc: 30–50% recovery của accuracy bị mất; 15–30% giảm memory mục tiêu ở cùng quality; 2–3 family; 3–6 closest baseline; 1 backend thật nếu có claim deployment. Recovery = (proposed−baseline)/(FP−baseline) với metric higher-is-better và FP>baseline; báo cả điểm tuyệt đối và CI. Nếu phát hiện nguyên bản mạnh, KPI kỹ thuật có thể thấp hơn.

## 7. Phương pháp làm việc

Vai trò: Principal (decision, budget), Literature, Novelty Auditor, Code Mining, Theory, Algorithm, Implementation, Experiment, GPU Manager, Statistics, Reviewer, Writing. Đây là vai trò logic; không có agent/job chạy ngầm ở thời điểm bàn giao. Có thể gộp vai trò để giảm overhead. Mỗi batch: hypothesis → control → pilot → evidence → kill/revise/scale → log. Ghi paper từ ngày đầu, tách placeholder khỏi claims. Mọi claim phải truy ngược tới paper gốc hoặc experiment ID.

Repository tối giản: literature/, research/, src/quantization/, src/proposed_method/, evaluation/, baselines/, configs/, tests/, experiments/, results/raw/, results/tables/, results/figures/, manuscript/, professor_proposal/. Pin model revision, commit, seed, dataset split, quant format, GPU and runtime. Không tải weights/caches vào ZIP nếu không cần; ghi checksum/link và license.

## 8. Sản phẩm cuối và tuần 4

Ngày 21: NeurIPS_Paper.pdf (bản thảo theo evidence), Supplementary_Materials.pdf, Professor_Proposal.pdf (5–8 trang), Professor_Presentation.pdf (15–20 slide mục tiêu), Complete_Research_Report.pdf, Quantization_Research_Repository.zip. Bao gồm code/config, raw logs, tables/figures, reproduction, closest-work comparison, proofs nếu có, limitations, future roadmap. Review 6 góc: novelty, math, algorithm, methodology, systems, related work/reproducibility. AI review không thay thế human review.

Tuần 4: independent reproduction, stronger baseline nếu thiếu, kiểm tra paper mới, verification chứng minh, chỉnh proposal/slide, repo cleanup. Tối đa 900h bổ sung nếu quota hợp lệ; không bắt đầu đề tài hoàn toàn mới. Nếu không đạt gate, trình giáo sư proposal có evidence thật và các câu hỏi mở, không tuyên bố paper A* đã sẵn sàng.

**Nguồn chính thức để kiểm tra quy định:** https://neurips.cc/public/guides/PaperChecklist và website NeurIPS 2027 khi công bố. Danh sách paper/repo là seed trong thư mục 02_RESEARCH_SEEDS.
