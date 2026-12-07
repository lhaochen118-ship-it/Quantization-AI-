# QUANTIZATION AI — MASTER HANDOFF
## Hồ sơ chuyển giao đầy đủ Phase 1–5 và toàn bộ các lần thực hiện
**Phiên bản tài liệu:** V9.0  
**Nguồn trạng thái mới nhất:** Quantization_AI_Handoff_Step05_V8.6  
**Ngày chốt hồ sơ:** 07/12/2026  
**Ngôn ngữ:** Tiếng Việt (giữ nguyên thuật ngữ kỹ thuật và ID gốc)

---

# 0. Mục đích, phạm vi và nguyên tắc đọc

Tài liệu này bàn giao toàn bộ tiến trình nghiên cứu Quantization AI từ Phase 1 đến Phase 5, bao gồm mọi lần thực hiện và mở rộng giả thuyết đã được lưu trong hồ sơ V8.6.

**Đây là tài liệu điều hướng và tổng hợp trạng thái, không thay thế các báo cáo gốc.** Toàn bộ báo cáo Markdown/PDF, CSV/JSON registry, raw logs, mã nguồn chẩn đoán, decision log, protocol, template và các bản archive lịch sử được giữ trong thư mục:

`COMPLETE_SOURCE_ARCHIVE_V8.6/`

Bản ZIP V8.6 gốc cũng được giữ riêng để bảo toàn provenance:

`Quantization_AI_Handoff_Step05_V8.6_original.zip`

Nguyên tắc bắt buộc khi tiếp nhận:

1. Phân biệt rõ literature findings, hypothesis, CPU diagnostic, LLM experiment và confirmed finding.
2. Không coi 283 registry entries của Phase 5 là 283 phát minh độc lập; có overlap giữa các vòng và với ý tưởng Phase 4.
3. Không nâng một kết quả synthetic/CPU thành kết luận cho LLM.
4. Không tuyên bố novelty đã được chứng nhận: full-text/code audit chưa hoàn tất.
5. Không tự mở rộng GPU budget hoặc tự chọn main method.
6. Không chuyển Phase 6 trước khi người dùng yêu cầu và các admission gates được đáp ứng.
7. Không sửa hoặc ghi đè dữ liệu lịch sử; mọi thay đổi mới phải có version, decision log, raw evidence và hash.

## 0.1. Thứ tự đọc trong chat mới

1. Tài liệu này: `MASTER_HANDOFF_PHASES_1_TO_5_V9.0.md`
2. `COMPLETE_SOURCE_ARCHIVE_V8.6/README_CHUYEN_GIAO.md`
3. `COMPLETE_SOURCE_ARCHIVE_V8.6/PROMPT_TIEP_TUC.md`
4. `COMPLETE_SOURCE_ARCHIVE_V8.6/HO_SO_CHUYEN_GIAO.md`
5. `COMPLETE_SOURCE_ARCHIVE_V8.6/05_STATE/RESEARCH_STATUS.json`
6. `COMPLETE_SOURCE_ARCHIVE_V8.6/05_STATE/decision_log.md`
7. `COMPLETE_SOURCE_ARCHIVE_V8.6/01_PLAN/MASTER_PLAN_21_DAYS.md`
8. Các báo cáo Phase 1–5 theo mục 3–8 bên dưới.

---

# 1. Executive state — trạng thái tại V8.6

| Hạng mục | Trạng thái nguồn |
|---|---|
| Phase 1 — Research Landscape | CONDITIONAL |
| Phase 2 — Deep Technical Review | CONDITIONAL |
| Phase 3 — Research Gaps & Novelty Audit | CONDITIONAL |
| Phase 4 — Research Ideas | CONDITIONAL |
| Phase 5 — Exploratory Experiments & Hypothesis Expansion | BLOCKED đối với LLM/GPU validation |
| Phase 6–12 | NOT_STARTED |
| GPU-hours thực tế đã ghi nhận | 0 |
| GPU quota/provider đã xác minh | Chưa |
| Official LLM pilots | 0 |
| Main candidate | Chưa chọn |
| Backup candidate | Chưa chọn |
| Confirmed LLM findings | 0 |
| Final test đã truy cập | Không |
| Novelty được chứng nhận | 0 |

V8.6 ghi nhận 36 giả thuyết mới của Round 6, nâng registry Phase 5 lên 283 entries (có overlap). Round 6 chỉ có CPU synthetic diagnostic; không có LLM/GPU run, không có real packed-kernel validation, không có official baseline reproduction và không có scope amendment.

**Provisional preference tại V8.6:** AF/AG/AJ chỉ được ưu tiên theo information value; AG/AJ là các hướng phương pháp có tiềm năng có điều kiện; AF product-only objective không vượt block reconstruction control. Đây không phải lựa chọn main/backup. Các pilot M04 gốc vẫn là phạm vi thực nghiệm được giữ làm authoritative plan.

## 1.1. Những gì đã thực sự hoàn thành

- Đã tạo và lưu đầy đủ hồ sơ nghiên cứu Phase 1–5.
- Đã sàng lọc literature, lập paper/repository databases, review chọn lọc paper/repository, xây dựng novelty matrix.
- Đã xây dựng 34 ý tưởng Phase 4, 7 proposed methods và 3 pilot designs.
- Đã chạy các CPU-only diagnostics ở Phase 5 và reanalysis trên raw CSV.
- Đã mở rộng hypothesis registry qua sáu vòng từ V8.1 đến V8.6.
- Đã lưu raw outputs, scripts, source audits, limitations, decision logs và manifests trong source archive.

## 1.2. Những gì chưa hoàn thành

- Chưa hoàn tất full-text review tất cả paper.
- Chưa hoàn tất code audit và pin commit của các baseline cạnh tranh.
- Chưa xác minh đầy đủ license, runtime, CUDA/GPU provider, quota, concurrency và reset.
- Chưa pin checkpoint/tokenizer/data/code revisions cho LLM pilots.
- Chưa chạy bất kỳ official LLM/GPU pilot nào.
- Chưa chứng minh một research gap là duy nhất trên toàn bộ literature.
- Chưa chọn main method, backup method hoặc chuyển sang Phase 6.

---

# 2. Mục tiêu nghiên cứu, phạm vi và tài nguyên

## 2.1. Mục tiêu nghiên cứu

Theo Master Plan V3/V8.6:

- Trong 21 ngày: hướng tới một bản thảo tiếng Anh theo chuẩn nghiên cứu NeurIPS, với thuật toán hoặc scientific finding nguyên bản nếu được kiểm chứng.
- Đầu ra dự kiến: manuscript, code tái lập, báo cáo kết quả, proposal 5–8 trang và slide trình bày cho giáo sư.
- Tuần 4 là buffer cho kiểm chứng, sửa bài và chuẩn bị proposal.
- Không có bảo đảm acceptance; deadline NeurIPS 2027 chưa được xác nhận trong hồ sơ.
- Hướng mặc định là PTQ cho LLM; QAT chỉ xem xét khi chi phí thấp và có lý do rõ ràng.
- Không khóa phương pháp trước evidence; không full pretraining, không sweep khổng lồ, không xây GUI/framework đa năng hoặc custom kernel nếu chưa cần.

Chiến lược nghiên cứu kết hợp literature-driven, problem-driven, mechanism-driven và engineering-driven research. Ưu tiên tìm hiểu cơ chế sai số và bài toán thực tế, sau đó phát triển method dựa trên bằng chứng.

## 2.2. Tài nguyên do người dùng cung cấp

| Tài nguyên | Giá trị người dùng báo | Trạng thái xác minh |
|---|---:|---|
| Số tài khoản GPU | 30 | Chưa xác minh provider/access |
| GPU | NVIDIA RTX PRO | Cần xác minh SKU cụ thể |
| VRAM mỗi GPU | 96 GB | Chưa kiểm tra runtime |
| Thời gian mỗi tài khoản | 30 giờ/tuần | Quota chưa xác minh |
| Tổng lý thuyết | 900 GPU-hours/tuần | Chỉ là ceiling do người dùng báo |
| 3 tuần | 2.700 GPU-hours | Không phải quota đã cấp |
| VRAM tổng số học | 2.880 GB | Bộ nhớ phân tán, không phải một pool chung |

Không chia sẻ credentials trong tài liệu. Không giả định 30 GPU có thể chạy đồng thời. Không giả định quota rollover giữa các tuần.

## 2.3. Ngân sách tổng thể trong Master Plan

| Tuần | Main budget | Reserve | Tổng ceiling |
|---|---:|---:|---:|
| Tuần 1 | 720h | 180h | 900h |
| Tuần 2 | 720h | 180h | 900h |
| Tuần 3 | 720h | 180h | 900h |
| Tổng 21 ngày | 2.160h | 540h | 2.700h |

Reserve không phải chỉ tiêu phải tiêu hết. Hạng mục chỉ mở sau gate; hạn mức tuần không tự động chuyển sang tuần kế tiếp.

## 2.4. Lộ trình 12 bước gốc

| Bước | Thời gian dự kiến | Công việc | Đầu ra |
|---|---|---|---|
| 1. Research Landscape | Ngày 1–2 | Literature, Qualcomm/VinAI, repo | Landscape + databases |
| 2. Deep Technical Review | Ngày 1–3 | Đọc sâu paper/repo | Technical reviews |
| 3. Gap Discovery | Ngày 2–3 | Gaps, novelty audit | Gap registry + novelty matrix |
| 4. Idea Generation | Ngày 2–3 | Hypotheses, methods, pilots | 5–10 proposals, 3 pilots |
| 5. Exploratory Experiments | Ngày 3–5 | Baselines, sensitivity, behavior, profiling | Findings + raw logs |
| 6. Direction Selection | Ngày 5 | Chọn hướng theo evidence | Main + backup, nếu đủ điều kiện |
| 7. Scientific Discovery | Ngày 5–8 | Mechanism, math, controls | Core insight |
| 8. Method Development | Ngày 7–11 | Prototype và complexity | Method + source |
| 9. Iterative Optimization | Ngày 10–14 | Tối ưu, freeze | Final method |
| 10. Validation | Ngày 14–18 | Held-out, baselines, hardware | Main tables + raw logs |
| 11. Internal Review | Ngày 18–20 | Mock reviewer, critical weaknesses | Review + rebuttal plan |
| 12. Paper & Deliverables | Ngày 21 | Paper, supplement, proposal, repo | Final handoff |

Lộ trình này là kế hoạch; việc hoàn thành Phase 1–5 không đồng nghĩa đã vượt các gate để thực hiện Phase 6–12.

---

# 3. Phase 1 — Research Landscape (V4, 05/12/2026)

## 3.1. Mục tiêu

- Khảo sát landscape quantization hiện tại.
- Xác minh metadata và nguồn sơ cấp.
- Phân loại theo tensor, precision, PTQ/QAT, architecture và deployment.
- Tách Qualcomm AI Research, VinAI và Residency; không gán affiliation nếu chưa có bằng chứng.
- Chuẩn bị shortlist cho Phase 2, không tuyên bố novelty tại bước này.

## 3.2. Phạm vi và độ bao phủ

| Hạng mục | Kết quả |
|---|---:|
| Paper titles đã sàng lọc | 127 |
| Abstract/excerpt từ nguồn sơ cấp | 53 |
| Metadata từ nguồn sơ cấp | 13 |
| Index-only | 61 |
| Trang sơ cấp đã kiểm tra | 66 |
| Full-text review hoàn chỉnh | 0 |
| Repository entries | 29 |
| Repository pages kiểm tra được | 28 |
| Repository không truy cập được | 1 |
| Paper shortlist cho Phase 2 | 30 |
| Repository shortlist cho Phase 2 | 12 |
| GPU-hours | 0 |

Không coi 61 index-only entries là paper đã đọc. Ngày/version trong database có thể là ngày phiên bản hiển thị hoặc ngày proceedings, không nhất thiết cùng một quy ước xuất bản. Đây không phải systematic review toàn diện hay citation graph đầy đủ.

## 3.3. Bốn cụm landscape

**A — Function & Geometry-Aware Quantization**
- FPTQuant, CAT, WUSH, TWLA, BoA/TurboBoA, Qronos, DRQ, Where Compression Hurts.
- Kết luận: function-space objective, transform/rotation, directional sensitivity và cross-layer interaction đã có đối thủ gần.
- Không được claim generic rotation, function-space loss hoặc cross-layer interaction đơn lẻ là novelty.

**B — Temporal Error Structure & Recurrent State**
- Recurrent state quantization, update direction, writeback, temporal accumulation và joint KV/state.
- Kết luận: update direction, stochastic rounding, temporal error và joint KV/state đã được nghiên cứu.
- Chỉ giữ câu hỏi có điều kiện thất bại hoặc tương tác cụ thể trên kiến trúc/độ dài khác.

**C — Decision-Preserving Quantization**
- Reasoning recovery, on-policy/self-generated trajectories, lookahead, token importance và frontier-aware calibration.
- Kết luận: “quantize decisions rather than weights”, critical-token weighting, rollout divergence hoặc token importance đơn lẻ không đủ novelty.

**D — Hardware / Deployment / hỗ trợ**
- Native FP4, legal code/scale, packing, kernel và latency.
- Kết luận: mixed precision/search/format legality tự thân không đủ; actual bytes, metadata, packing và backend phải được kiểm tra.

## 3.4. Kết quả và quyết định

- A/C được giữ làm hàng đợi đọc sâu đồng ưu tiên.
- B chỉ giữ nếu có câu hỏi độc lập và instrumentation khả thi.
- D là ràng buộc triển khai và baseline, không mặc định là paper topic.
- Không chọn main candidate.
- Phase 1: CONDITIONAL vì 61 index-only, repo chưa pin commit, code/affiliation chưa hoàn chỉnh.

## 3.5. File gốc

`outputs/step_01/`
- `01_Research_Landscape.md/.pdf`
- `paper_database.csv`
- `repository_database.csv`
- `research_trends.md`
- `qualcomm_research.md`
- `source_audit.md`
- `screening_summary.json`
- `step02_paper_shortlist.csv`
- `step02_repository_shortlist.csv`

---

# 4. Phase 2 — Deep Technical Review (V5, 05/12/2026)

## 4.1. Phạm vi thực hiện

- 30 paper profiles.
- 29 paper có HTML được truy cập ở các đoạn/mục chọn lọc.
- 1 paper chỉ abstract (P043).
- 12 repository profiles qua README/cây thư mục/trang file.
- Không clone, pin commit, cài đặt, chạy source code hoặc reproduce.
- GPU-hours: 0.
- Gate: CONDITIONAL.

## 4.2. Kết luận kỹ thuật chính

**A — Function/geometry/reconstruction**
- Local reconstruction không đồng nghĩa end-to-end task loss.
- Function-preserving transform, concentration/alignment, attention-aware curvature, robust refinement và tangent interaction đã có đối thủ.
- Tangent interaction không luôn cải thiện ranking; exact isolated-vector và joint perturbation là controls bắt buộc.
- Không chỉ thêm JVP hoặc cross-layer term rồi claim novelty.

**B — Recurrent state**
- STEPQuant, LoReS, LRB/BDR, decay-aware allocation và joint KV/state đã phủ nhiều cơ chế.
- Không ghép các thành phần có sẵn rồi gọi là mới.
- Phải tách teacher-forced với free-running, kiểm soát writeback, effective bytes và metric nonlinearity.

**C — Reasoning / decision**
- RSQ đã dùng token importance; FAIR-Calib dùng frontier/margin; OnQ dùng student trajectories; LAQuant dùng lookahead.
- Phải tách local-logit preservation khỏi task-level consequences.
- Token inflation phải tính vào time-to-solution, không chỉ tokens/s.

**D — Format / deployment**
- CHALICE và curvature replay đã nghiên cứu legal code/scale.
- Không so INT4 với FP4 nếu không tính metadata, packing và backend.
- Không dùng bảng tác giả như leaderboard liên phương pháp.

## 4.3. Khung toán học tổng hợp của Phase 2

Với \(Y=WX\), \(E=Q(W)-W\):

\[
\|EX\|_F^2=\operatorname{tr}(E\,XX^\top E^\top)
\]

Đây là local reconstruction, không phải loss đầu cuối.

Nếu input đã bị upstream quantization thành \(X_q\):

\[
Q(W)X_q-WX=EX+Q(W)(X_q-X)
\]

Vì vậy local error có thể bỏ qua upstream mismatch. Qronos/TurboBoA đã xử lý một phần cơ chế này; công thức đại số không phải theorem mới.

Ở cấp logit, \(g_l=J_l\operatorname{vec}(E_l)\); tổng bình phương gồm năng lượng riêng và tích chéo. Phải xét nonlinear remainder và prefix distribution shift.

Với recurrent state, dưới transition cố định \(A_t\):

\[
\delta_t=A_t\delta_{t-1}+e_t
\]

Nếu \(A_t\) phụ thuộc state/prefix thì cần thêm residual; không mặc định lỗi độc lập theo thời gian.

Ở deployment, báo task success, token count, truncation, actual bytes và latency; tokens/s đơn lẻ không đủ.

## 4.4. Strong baseline admission được đề xuất

- Tier 1: BF16, RTN, GPTQ, AWQ, QuaRot (theo tensor scope tương thích).
- Tier 2: WUSH/CAT/FPTQuant, Qronos/BoA/TurboBoA/DRQ, RSQ/LAQuant/OnQ.
- Tier 3: STEPQuant, LoReS, LRB/BDR, KIVI và joint KV/state khi phù hợp.
- Mọi so sánh phải match model revision, group size, format, tensor scope, calibration tokens, effective bytes, seed, quantization time và evaluation budget.
- Với QAT phải báo teacher calls, rollout tokens, train steps và GPU-hours.
- Với reasoning phải cố định paired prompts, stop rules, max tokens và truncation.

## 4.5. File gốc

`outputs/step_02/`
- `02_Deep_Technical_Review.md/.pdf`
- `paper_reviews/` — 30 hồ sơ
- `repository_reviews/` — 12 hồ sơ
- `method_comparison.csv/.xlsx`
- `repository_comparison.csv`
- `technical_findings.csv`
- `limitations.md`
- `raw_evidence/access_log.md`

---

# 5. Phase 3 — Research Gaps & Novelty Audit (V6/V6.1, 05/12/2026)

## 5.1. Quy mô audit

- 20 câu hỏi/gap được phản biện.
- 3 AUTHOR_LIMITATION.
- 7 REPORTED_LIMIT_SCOPE.
- 10 CONJECTURE.
- 17 KEEP.
- 3 SUPPORT_ONLY.
- 30 legacy hypotheses được disposition.
- 12 nguồn mới ở mức xác minh khác nhau; 2 nguồn cũ mở lại.
- 0 gap được chứng nhận là duy nhất trên toàn bộ literature.
- GPU-hours: 0.
- Gate: CONDITIONAL.

Phân loại:
- `AUTHOR_LIMITATION`: closest work tự nêu limitation; không chứng minh mọi paper khác bỏ qua.
- `REPORTED_LIMIT_SCOPE`: phạm vi/kết quả được báo cáo gợi ra câu hỏi; chưa xác nhận không có giải pháp.
- `CONJECTURE`: suy luận chưa có bằng chứng gap tồn tại hoặc độc đáo.
- `KEEP`: giữ câu hỏi cho Phase 4, không chọn method.
- `SUPPORT_ONLY`: tiêu chí/đối chứng, không đủ novelty độc lập.

## 5.2. Hai phản chứng quan trọng

- CASA làm cho generic cross-layer interaction không còn đủ novelty.
- OnPTQ làm cho generic counterfactual calibration không còn đủ novelty.
- Global granularity là mandatory comparator cho local repair.
- Upstream plan có thể làm thay đổi sensitivity.
- P043 cho thấy rotation có thể đổi dấu hiệu quả giữa MXFP4 và NVFP4 trong setting của tác giả; không ngoại suy thành quy luật chung.

## 5.3. Danh mục 20 gaps

1. G03-01 — Nonlocal residual-stream interaction.
2. G03-02 — Ranh giới hiệu lực của linearization trên LLM INT2/3.
3. G03-03 — Rank correlation và regret của cấu hình feasible.
4. G03-04 — Functional-subspace protection so với global granularity.
5. G03-05 — Transform transfer giữa các domain.
6. G03-06 — Sensitivity stability khi budget/upstream plan thay đổi.
7. G03-07 — Hậu quả dài hạn/stochastic của token flip.
8. G03-08 — State selection theo consequence thay vì boundary flip.
9. G03-09 — Tool-call/action-chain decision errors.
10. G03-10 — Token inflation và success-constrained latency.
11. G03-11 — Selective decision preservation dưới shift.
12. G03-12 — Risk migration khi quantizer thay đổi.
13. G03-13 — Tail-risk retention khi rare updates tồn tại lâu.
14. G03-14 — Điều kiện stochastic rounding có lợi/hại.
15. G03-15 — KV/state coupling trong free-running dài hạn.
16. G03-16 — Chi phí bypass cho update nhỏ.
17. G03-17 — Dự báo rotation sign giữa FP4 formats.
18. G03-18 — Weight-vs-activation precision trade-off.
19. G03-19 — Latency đến task success thay vì tokens/s.
20. G03-20 — Portable recipe với parity và backend cost.

## 5.4. Quy tắc novelty và metric

- Dùng exact joint logits và residual contrasts; phân biệt nonlinear residual với cross terms trong quadratic norm.
- Regret phải đo trên legal feasible configurations và cùng bytes/query budget.
- Decision consequence phải dùng shared prefix, policy và horizon cố định; tách harmful/helpful flips.
- Recurrent state phải tách teacher-forced và free-running; cùng write interval và actual bytes.
- FP4 claims phải dựa trên format/backend thật, không suy luận speed từ fake quantization.

## 5.5. File gốc

`outputs/step_03/`
- `03_Research_Gaps.md/.pdf`
- `hypothesis_disposition.csv`
- `novelty_matrix.csv/.xlsx`
- `practical_problems.md`
- `prior_source_links.csv`
- `source_addendum.csv`
- `unsolved_problems.md`
- `raw_evidence/access_log.md`

---

# 6. Phase 4 — Research Ideas (V7, 05/12/2026)

## 6.1. Quy mô và scoring

- 34 hypotheses/diagnostics.
- 7 proposed methods.
- 3 pilot designs.
- 18 literature audit records; 17 live selected-source checks.
- 5 repository pages.
- 21 ideas bị reject/merge/defer.
- GPU-hours: 0.
- Gate: CONDITIONAL.
- Không có confirmed novel idea; không chọn main/backup.

Scoring rubric:
- Novelty 25
- Importance 20
- Evidence 20
- Theory 15
- Practicality 10
- Feasibility 10

Scores là triage chủ quan, không phải xác suất accept. Hard gates về novelty/code/compute đều pending.

## 6.2. 34 hypotheses I04-01 đến I04-34

1. I04-01 Sparse nonlocal interaction graph.
2. I04-02 Finite-perturbation validity certificate.
3. I04-03 Local decision regret, không chỉ rank correlation.
4. I04-04 Third-order residual stress test.
5. I04-05 Global-versus-local marginal return envelope.
6. I04-06 Scale precision versus extra code bits.
7. I04-07 Transform transfer failure predictor.
8. I04-08 Plan-conditioned tail surprise.
9. I04-09 Feasible exchange integrality gap.
10. I04-10 Calibration diversity as residual coverage.
11. I04-11 Swap hysteresis diagnosis.
12. I04-12 Layer rescue saturation test.
13. I04-13 Signed execution advantage quantization.
14. I04-14 Sequential rollout value estimation.
15. I04-15 Semantic action equivalence class.
16. I04-16 Beneficial flip veto.
17. I04-17 Risk migration occupancy audit.
18. I04-18 Coverage-aware replay reservoir.
19. I04-19 Success-constrained stopping distortion.
20. I04-20 Value-of-continuation calibration.
21. I04-21 Shift-robust abstention frontier.
22. I04-22 Utility-sensitive probability coarsening.
23. I04-23 Recovery versus irreversibility of tool errors.
24. I04-24 Read-conditioned rare-write survival.
25. I04-25 Rounding variance-bias crossover.
26. I04-26 Coupling under token divergence.
27. I04-27 Bypass eviction based on future read.
28. I04-28 Rare-event state failure stress distribution.
29. I04-29 FP4 format rotation sign predictor.
30. I04-30 Weight-activation marginal resource curves.
31. I04-31 Task-success-normalized deployment frontier.
32. I04-32 Packed parity failure localization.
33. I04-33 Budget interpolation failure certificate.
34. I04-34 Delayed-value calibration truncation bound.

## 6.3. Bảy proposed methods

| ID | Method | Vai trò |
|---|---|---|
| M04-01 | Conditional Nonlocal Residual Graph (CNRG) | Pilot 3 |
| M04-02 | Packable Granularity Return Envelope (PGRE) | Pilot 2 |
| M04-03 | Signed Execution-Advantage PTQ (SEA-PTQ) | Pilot 1 |
| M04-04 | Occupancy-Calibrated Risk Replay (OCRR) | Deferred |
| M04-05 | Continuation-Value Calibration (CVC) | Deferred |
| M04-06 | Read-Conditioned Rare-Write Retention (RCRR) | Deferred |
| M04-07 | Format-Dependent Rotation Sign Test (FDRS) | Deferred |

## 6.4. Ba pilot designs được giữ làm phạm vi gốc

| Thứ tự | Candidate | Score | Câu hỏi chính |
|---|---|---:|---|
| 1 | SEA-PTQ / M04-03 | 89 | Signed execution utility có tốt hơn dense-decision fidelity? |
| 2 | PGRE / M04-02 | 88 | Khi nào local repair tốt hơn global granularity? |
| 3 | CNRG / M04-01 | 82 | Residual interaction có thêm giá trị ngoài CASA/CoopQ? |

Không chọn main/backup. CNRG có novelty risk cao hơn; PGRE có đường negative result rõ; SEA có ứng dụng nhưng cần verifier/task calibration controls.

## 6.5. Pilot gates và ngân sách

Mỗi candidate có staged caps:
- Cheap tier: 12h.
- Pilot tier: 36h.
- Conditional expansion: 72h.
- Tổng ceiling theo ba tier: 120h/candidate, chỉ mở theo gate và authorization; không phải GPU đã được cấp/tiêu.

Pilot design chi tiết:
- SEA: 2 models; cheap 12h; pilot 36h; expansion 72h. Primary task success; harmful/helpful flip, tokens/success; cùng teacher-token budget; OnPTQ/DPQ/RSQ/FragCal-DC controls.
- PGRE: legal byte ledger; global granularity vs local patches; actual integer bytes; GPTQ/RTN, BALANCER-compatible baseline; crossover rule fit trên calibration; no crossover = negative result.
- CNRG: exact residuals, adjacent/far pairs, anchors, equal query budget; CASA, CoopQ/SPQE, MixQuant v2, direct search; regret so oracle; novelty beyond SPQE required.

## 6.6. File gốc

`outputs/step_04/`
- `04_Research_Ideas.md/.pdf`
- `idea_ranking.csv/.xlsx`
- `hypothesis_registry.json`
- `pilot_design.md`
- `pilot_registry.csv`
- `ranking_sensitivity.csv`
- `rejection_log.md`
- `limitations.md`
- `source_audit.csv`
- `repository_audit.csv`
- `candidate_proposals/M04-01...M04-07`

---

# 7. Phase 5 — Exploratory Experiments & Hypothesis Expansion

Phase 5 có một lần thực nghiệm CPU gốc (V8) và sáu vòng mở rộng hypothesis (V8.1–V8.6). Sáu vòng mở rộng là các lần thực hiện tiếp theo của Phase 5, không phải sáu phase mới.

## 7.1. Phase 5 baseline — V8 (05/12/2026)

**Gate:** BLOCKED — CPU diagnostics only. Không CUDA/GPU, không runtime download model/repo, không official LLM pilot. Không final-test access. Actual GPU-hours = 0.

### Environment và protocol thực tế
- PyTorch 2.10.0+cpu; `cuda.is_available=False`; không có thiết bị CUDA; `nvidia-smi` không tồn tại.
- DNS runtime tới Hugging Face/GitHub bị lỗi.
- CPU diagnostic dùng deterministic setup, seeds 11/23/37, một thread.
- Digits data, MLP 6 blocks 64×64, plain và residual variants; synthetic policy environment.
- RTN symmetric W3/W4/W8, per-row group, FP16-rounded scales.
- Custom payload tính integer code + scales + FP32 non-quantized parameters; không phải native deployment format.
- Decode FP32; không đo latency, VRAM, tokens/s hay real packed-kernel speed.
- Calibration chọn candidates; dev chỉ dùng để tính regret hồi cứu.

### SEA-PTQ — Signed Execution-Advantage
- 3 seeds, 16 candidates/seed, 48 candidates.
- Signed utility, unsigned utility, KL, flip và RTN controls.
- Mean success: signed 80.04%, flip 79.79%, unsigned 79.33%.
- Signed vs unsigned theo seed: +3.00 pp, −0.875 pp, 0 pp.
- Kết luận: mixed; không có robust advantage. Toy utility và injected demo noise là optimistic; chưa có long rollout/teacher-token parity.
- Không được dùng để xác nhận SEA-PTQ trên LLM.

### PGRE — Packable Granularity Return Envelope
- 6 mạng × 128 configs = 768 configurations.
- 18 comparisons (6 networks × 3 budget caps).
- Local wins 12/18, global wins 6/18; không có exact byte matches (0/18).
- Plain: local 3 wins, global 6; residual: local 9 wins, global 0.
- Chọn local/global bằng calibration NLL giảm regret khoảng 2.38% so always-global trong diagnostic; thấp hơn mục tiêu 15%.
- Kết luận: inconclusive; cap-only không chứng minh equal-byte crossover.

### CNRG — Conditional Nonlocal Residual Graph
- 6 mạng, 20 plans mỗi mạng; 120 triple rows.
- Vector pair proxy RMSE 0.00017734 so với additive 0.00027026, giảm khoảng 34.4%.
- Nhưng dev regret của vector additive, vector pair và loss pair đều là 0.00392606.
- Direct search 15 queries có regret 0.00375814.
- Kết luận: proxy fit tốt hơn không chuyển thành allocation benefit trong grid đã đo; không promote CNRG.

### Reproducibility và quyết định
- Hai lần chạy CPU; 7 CSV khớp byte-for-byte.
- 234 metric rows; 768 PGRE plan rows; 120 CNRG triple rows; 48 SEA candidates.
- Không dùng final test.
- SEA mixed; PGRE inconclusive; CNRG negative đối với proxy đã thử.
- Tất cả LLM hypotheses vẫn UNTESTED/BLOCKED.

## 7.2. Round 1 — V8.1: 80 hypotheses (05/12/2026)

- 80 hypotheses, nhóm A–H, 8 groups.
- 12 experiment suites.
- 15 ranked directions.
- 15 priority tests.
- Priority: 33 P0, 42 P1, 5 P2.
- Design-only; không có thêm GPU-hours hoặc model experiments.
- Không cộng 34 ý tưởng Phase 4 vào 80 để tuyên bố 114 phát minh độc lập.

Nhóm:
- A — Bản chất và sự lan truyền sai số.
- B — Phân bổ bit và granularity.
- C — Reasoning và AI Agent.
- D — Calibration và generalization.
- E — Hình học và tối ưu hóa.
- F — Kiến trúc và bộ nhớ trạng thái.
- G — Hardware và hiệu quả triển khai.
- H — Quy luật tổng quát và phương pháp đánh giá.

## 7.3. Round 2 — V8.2: 48 hypotheses (06/12/2026)

- 48 hypotheses I01–N08.
- Priority: 12 P0, 28 P1, 8 P2.
- 7 experiment suites, 6 deep directions, 16 source records.
- CPU reanalysis trên dữ liệu V8; không train/quantize thêm model; GPU-hours 0.

Nhóm:
- I — Search, transfer và statistical decisions.
- J — Discrete geometry và repairability.
- K — Reasoning, utility và causal intervention.
- L — Calibration design và generalization.
- M — Temporal memory dynamics.
- N — Quantization composition.

**Finding CNRG:** vector additive/pair truy hồi top-3 calibration configs; calibration selection regret = 0; calibration oracle vẫn có dev regret 0.003926. Trong grid đó, transfer gap calibration→development chiếm phần regret; không suy rộng sang LLM.

**Finding PGRE:** giao actual-byte feasible set giữa global và local rỗng trong 6 mạng (0 exact matches trong 768 rows); không thể gọi các so sánh trước là equal-byte crossover.

**Finding SEA:** signed ranking có tín hiệu ở một số seed nhưng yếu ở seed 23; không có robust selection guarantee.

## 7.4. Round 3 — V8.3: 42 hypotheses (06/12/2026)

- 42 hypotheses O01–T07.
- Priority: 9 P0, 25 P1, 8 P2.
- 6 experiment suites, 6 deep directions, 17 source records.
- CPU reanalysis dữ liệu cũ; không chạy model mới/GPU.

Nhóm:
- O — Discrete allocation structure.
- P — Autoregressive trajectory dynamics.
- Q — Quantization lattice và discrete geometry.
- R — Functional routing trong MoE.
- S — Measurement theory và evaluation validity.
- T — Checkpoint transfer và quantization scaling.

Reanalysis:
- 2.304 single-layer upgrade edges.
- 842 edges có dev harm vượt ngưỡng mô tả \(10^{-4}\).
- 550 calibration–development sign reversals.
- 2.880 interaction squares.
- 624 complementarity và 858 substitution theo ngưỡng mô tả.
- Legal dominance: 13/18 comparisons.
- Greedy replay: 36 cases; greedy calibration oracle parity: 36/36.
- Mean greedy dev regret: 0.0024809608.
- 5 rerun CSVs identical.

Diễn giải: có tín hiệu non-monotonicity và interactions trên toy CPU data, nhưng greedy vẫn đạt calibration oracle trong 36 trường hợp. Không suy rộng thành định luật LLM; không mở search algorithm phức tạp nếu chưa có LLM regret.

## 7.5. Round 4 — V8.4: 42 hypotheses (07/12/2026)

- 42 hypotheses U01–Z07, 6 groups.
- 4 proposed methods.
- 12 priority tests, 6 experiment suites.
- 17 source records; partial audit.
- Không có new model/GPU evaluation; chỉ descriptive reanalysis dữ liệu V8.3.

Nhóm:
- U — Numerical execution & packed kernels.
- V — RoPE-conditioned Q/K projection quantization.
- W — End-to-end RAG quantization.
- X — Safety-circuit preservation.
- Y — Compression composition/operator order.
- Z — Dynamic serving/workload-conditioned quantization.

Proposed methods:
- PKR-PTQ — Packed-Kernel Robust PTQ.
- RPC-Q — RoPE-Phase-Calibrated Q/K Projection PTQ.
- CCS-PTQ — Causal-Circuit-Constrained Safety PTQ.
- RAG-QB — End-to-End RAG Quantization Budgeting.

Novelty boundaries:
- Không claim generic error cancellation, representation-kernel preservation, calibration-free dual scaling, generic kernel nondeterminism, KV-cache long-context allocation, generic safety circuit hay generic E2E RAG benchmark là mới.
- Cần phân biệt weight-only Q/K projection với KV-cache quantization.
- Các candidate mới cần scope amendment; không thay thế M04 gốc.

## 7.6. Round 5 — V8.5: 35 hypotheses (07/12/2026)

- 35 hypotheses AA01–AE07, 5 groups.
- 5 proposed methods; 12 priority tests.
- 22 source audit records; 13 novelty crosswalk records.
- CPU synthetic 4-bit scalar codeword mapping; không có LLM/GPU run.

Nhóm:
- AA — Vocabulary reachability geometry.
- AB — Grammar-conditioned quantization.
- AC — Fault-channel-aware quantization.
- AD — Context–prior arbitration.
- AE — Causal self-explanation fidelity.

Proposed methods:
- FCA-PTQ — Fault-Channel-Aware Code Assignment.
- VocabReach-PTQ — Reachability-Constrained Output-Head Quantization.
- GSA-PTQ — Grammar-State-Aware Quantization.
- LEP-PTQ — Late Evidence Pathway Preservation.
- CEF-PTQ — Causal Explanation Fidelity PTQ.

Toy diagnostic:
- 4-bit scalar codebook, 16 equally spaced levels.
- 3 scenarios, 5 seeds/scenario, 20.000 swap proposals/seed.
- Uniform IID: 0.0% reduction vs natural binary.
- Center-heavy + MSB-dominant: 89.0% reduction.
- Skewed + LSB-dominant: 26.1% reduction.
- Kết quả synthetic only; decode overhead, real fault channel, packed format và task-level effects chưa đo.

Provisional candidates: FCA-PTQ, LEP-PTQ, VocabReach-PTQ. Không chọn main/backup; không cấp thêm GPU.

## 7.7. Round 6 — V8.6: 36 hypotheses (07/12/2026)

- 36 hypotheses AF01–AK06, 6 groups.
- 6 conditional method concepts.
- 12 priority tests.
- 23 source audit records, partial review.
- 1 synthetic CPU diagnostic: 1.960 config evaluations, 120 selection rows.
- Không LLM/GPU, không real packing, không official comparator reproduction.

Nhóm:
- AF — Multiplicative computation / SwiGLU.
- AG — In-context rule learning.
- AH — Rate–distortion and coding.
- AI — Multimodal functional alignment.
- AJ — Intervention-preserving PTQ.
- AK — Diffusion conditional dynamics.

Proposed methods:
- MPQ-6 — Multiplicative Path Quantization.
- REI-PTQ — Rule-Equivariant In-Context PTQ.
- JRP-PTQ — Jacobian-Response Preserving PTQ.
- TRD-Q — Tile-Constrained Rate–Distortion Quantization.
- MCR-Q — Modal Counterfactual Response PTQ.
- GCD-Q — Guidance-Contrast Distortion PTQ.

CPU synthetic SwiGLU:
- 10 seeds × 2 correlation settings × 2 bit widths × 49 clipping pairs = 1.960 config evaluations.
- 512 calibration vectors và 1.024 development vectors cho mỗi seed-condition.
- Synthetic 64×32 gate/up, 32×64 down; RTN symmetric W3/W4, FP16-rounded scales.
- Product objective và full block-output reconstruction được so sánh.
- Block reconstruction thắng về mean improvement trong cả bốn cells.
- Product-only objective không được hỗ trợ như method mới; AF vẫn là mechanism diagnostic, chưa phải LLM result.

---

# 8. Tổng hợp hypothesis registry và cách hiểu đúng

## 8.1. Registry theo nguồn

| Nguồn | Entries | Namespace |
|---|---:|---|
| Phase 4 | 34 | I04-01 … I04-34 |
| Phase 5 Round 1 | 80 | A–H |
| Phase 5 Round 2 | 48 | I–N |
| Phase 5 Round 3 | 42 | O–T |
| Phase 5 Round 4 | 42 | U–Z |
| Phase 5 Round 5 | 35 | AA–AE |
| Phase 5 Round 6 | 36 | AF–AK |
| Phase 5 cumulative | 283 | Có overlap |
| Combined index rows | 317 | 34 + 283, có overlap |

Con số 317 là số record trong combined index nếu cộng Phase 4 và Phase 5. Nó không phải số ý tưởng độc lập, số novelty claims hay số giả thuyết đã xác nhận.

## 8.2. Priority semantics

- P0: ưu tiên kiểm tra sớm, nếu có tiền đề.
- P1: thực hiện khi P0 hoặc dependency đạt.
- P2: exploratory/deferred.
- P0 không đồng nghĩa được cấp GPU.
- Threshold trong hypothesis cards là proposed screening/kill criteria, không phải kết quả đã đạt hay power guarantee.

## 8.3. Full hypothesis index

`MASTER_HYPOTHESIS_INDEX.csv` trong gói V9.0 giữ từng record từ:
- Phase 4 `idea_ranking.csv`
- Phase 5 Round 1 `hypotheses_80.csv`
- Round 2 `hypotheses_round2_48.csv`
- Round 3 `hypotheses_round3_42.csv`
- Round 4 `hypotheses_round4_42.csv`
- Round 5 `hypotheses_round5_35.csv`
- Round 6 `hypotheses_round6_36.csv`

Các trường gốc được bảo toàn trong cột `raw_fields_json`; cột chuẩn hóa giúp tìm kiếm nhanh. Các registry gốc vẫn được giữ nguyên trong source archive.

---

# 9. Scientific findings — evidence ledger tổng hợp

## 9.1. Literature findings (không phải findings thực nghiệm của nhóm)

1. Function-space, directional sensitivity, cross-layer interactions, transforms và geometry đã có nhiều công trình gần.
2. Recurrent update direction, temporal error, writeback và joint KV/state đã được nghiên cứu.
3. Reasoning recovery, lookahead, token importance và frontier-aware calibration đã có đối thủ.
4. Global granularity là control bắt buộc khi so với local repair.
5. Actual bytes, legal packing, scale metadata và native backend là điều kiện cần cho deployment claims.
6. Generic error cancellation, representation-kernel objective, dual row/column scaling, generic kernel nondeterminism, KV-cache long-context allocation, generic safety circuits và E2E RAG benchmark không được nhận là novelty tự thân.

## 9.2. CPU findings (chỉ trong toy settings)

- SEA: signed utility mixed; không robust advantage.
- PGRE: local wins 12/18 nhưng 0 exact byte matches; không xác nhận crossover.
- CNRG: vector pair proxy RMSE giảm ~34.4% nhưng dev allocation regret không giảm.
- Round 2: calibration oracle cũng không tốt hơn dev oracle; transfer gap là điểm nghẽn trong grid đã đo.
- Round 3: nhiều upgrade edges gây dev harm; có sign reversals và interactions; greedy vẫn bằng calibration oracle trong 36 replay cases.
- Round 4: chỉ reanalysis mô tả, không có model evaluation mới.
- Round 5: codeword mapping heuristic tốt trong một số synthetic fault scenarios nhưng không trong uniform IID.
- Round 6: full block reconstruction vượt product-only objective trong synthetic SwiGLU diagnostic.

## 9.3. Không có confirmed LLM finding

Tất cả kết quả trên chưa chứng minh hiệu quả trên Qwen/Llama, chưa phải NeurIPS-level evidence và không được mô tả là validated LLM result.

---

# 10. Novelty boundaries và các hướng cần tránh claim quá mức

- Không claim generic function-space objective / cross-layer interaction / temporal correlation / critical-token weighting.
- Không claim generic signed utility, counterfactual calibration hoặc token importance.
- Không claim generic reachability geometry; đã có nghiên cứu silenced tokens/convex-hull diagnostics.
- Không claim generic bit-flip injection hoặc robust inference; FCA cần chứng minh codeword assignment mới dưới actual packed-format decode constraint.
- Không claim generic context-prior late-layer reversal; cần chứng minh PTQ-specific causal mechanism và byte-matched repair.
- Không claim generic self-explanation quality; CEF cần intervention-grounded causal fidelity.
- Không claim generic kernel nondeterminism, representation-kernel preservation, SINQ-style dual scaling hoặc generic MoE hierarchical allocation.
- Không claim generic KV-cache quantization, RAG benchmark, safety circuits hoặc VLM modality sensitivity.
- Không claim generic trellis/entropy coding, CFG residual correction hoặc activation steering under compression.
- Không claim SwiGLU joint reconstruction là mới nếu full block reconstruction đã là stronger control.

Mọi novelty statement phải đi kèm closest-work table, exact section/equation comparison, code audit, commit hash và reproduction status.

---

# 11. GPU admission, experiment protocol và reproducibility

## 11.1. Trước bất kỳ GPU job nào

1. Xác minh provider, quyền sử dụng, exact GPU SKU, VRAM, CUDA/runtime, quota/reset, concurrency, storage và thời lượng session.
2. Xác minh model/dataset/repository licenses.
3. Pin model checkpoint SHA, tokenizer revision, dataset manifests, code commit và environment.
4. Freeze calibration/select/dev/final splits theo document/episode/template-level; lưu hash. Final split phải locked.
5. Smoke test BF16 và RTN; xác nhận output parity, serialization và model loading.
6. Reproduce strong baselines trước khi so sánh method mới.
7. Viết run card: hypothesis, prediction, baseline, controls, primary metric, kill criterion, budget, seeds, split hash.
8. Ghi mọi failed/invalid run; không xóa khỏi registry.

## 11.2. Các model/data dự kiến trong pilot gốc

- A pilots: Qwen3-1.7B và Llama-3.2-3B base; chỉ scale sau gate.
- Scale nếu pass: Qwen3-8B và Llama-3.1-8B base.
- C pilot: Qwen3-4B và Llama-3.2-3B-Instruct; giữ template/decoding cố định.
- Calibration A: C4 English train; disjoint C4 validation; WikiText-2 validation; ARC-Easy/HellaSwag subsets theo license và split.
- C: synthetic deterministic mock tools, GSM8K train calibration/dev, MATH secondary nếu đủ điều kiện.
- Không pool raw NLL qua tokenizer/model families.
- Không dùng final test để chọn hyperparameters, candidates, calibration hoặc method.

Các checkpoint này là kế hoạch đề xuất, chưa phải model đã pin hoặc tải thành công.

## 11.3. Baselines bắt buộc

- BF16 reference.
- RTN.
- GPTQ.
- AWQ.
- QuaRot/SpinQuant hoặc transform baselines khi tensor scope phù hợp.
- Candidate-specific closest comparators: CASA, CoopQ/SPQE, MixQuant v2, OnPTQ, DPQ, RSQ, FragCal-DC, BALANCER, DRQ, CoreQ, KernelQuant, SINQ và các method gần tương ứng.
- Nếu baseline quan trọng không thể reproduce hoặc adaptation không faithful: ghi BLOCKED/INCONCLUSIVE; không thay bằng baseline yếu hơn.

## 11.4. Matching và metrics

- Same checkpoint, tokenizer, quantized tensor scope, legal format, group size, scale dtype, calibration tokens, candidate/query budget và decoding settings.
- Actual serialized bytes phải gồm weights, scales, zero points, padding, headers, low-rank factors và unquantized tensors.
- Chỉ tuyên bố speed khi real packed kernel được chạy.
- Report NLL/perplexity, task success, harmful/helpful flips, token count, tokens/success, latency p50/p95, throughput, peak memory, energy nếu đo được.
- Paired bootstrap theo document/episode/image-prompt; không xem token/layer là independent samples.
- Report 95% CI và per-family results; Holm correction cho primary family theo protocol.
- Screening thresholds là engineering stop rules, không thay thế confirmatory statistical design.

---

# 12. Current decision log — các quyết định quan trọng cần giữ

1. D001: Mục tiêu manuscript kiểu NeurIPS trong 21 ngày; tuần 4 buffer.
2. D002: PTQ LLM mặc định; QAT giá rẻ tùy điều kiện.
3. D003: A/B/C cạnh tranh, A chỉ provisional; không chốt method.
4. D004: shortlist D3, select D5, freeze D14 theo timeline gốc.
5. D005: 720h main + 180h reserve/tuần, phụ thuộc quota verification.
6. D006: Stepwise outputs + cumulative ZIP.
7. D007: Phase1 giữ A/C cùng ưu tiên, B chọn lọc.
8. D008: Không claim generic geometry/coupling/critical-token weighting/search là novelty.
9. D009: Phase1 CONDITIONAL; không tự động advance.
10. D010: Preserve V3 controls, archive nguyên bản khi cập nhật state.
11. D011: Step2 theo yêu cầu người dùng; 30 paper/12 repo profiles; no GPU.
12. D012: Phase3 20 gaps; không có unique gap được chứng nhận.
13. D013: Phase4 34 hypotheses, 7 methods, 3 pilot designs; không chọn main/backup.
14. D014: Phase5 được user ủy quyền; do GPU/runtime không khả dụng, scope amended sang CPU diagnostics.
15. D015: SEA mixed; PGRE inconclusive; CNRG proxy RMSE tốt hơn nhưng allocation regret không cải thiện.
16. D016: Phase5 BLOCKED; không promote, không Step6.
17. D017–D020: Round 3 giữ 42 design-only tests; tách non-monotonicity/submodularity/regret; exact-byte parity bắt buộc; 0 GPU.
18. Round 4: U–Z 42 design-only; không claim lại generic mechanisms đã có.
19. Round 5: AA–AE 35 design-only; FCA/LEP/VocabReach provisional only.
20. Round 6: AF–AK 36 design-only; MPQ/REI/JRP/TRD/MCR/GCD conditional only; product-only AF không vượt block control.

Decision log chi tiết nằm tại `05_STATE/decision_log.md`; đây là trích yếu, không thay thế lịch sử gốc.

---

# 13. Blockers hiện tại

1. 61 index-only papers chưa được xác minh từng metadata/abstract; 2 metadata rows thiếu authors.
2. Repository commit pins và phần lớn license chưa xác minh.
3. Runtime DNS và repo/model download bị chặn ở các lần thực hiện trước.
4. Qualcomm AI Residency attribution chưa được chứng minh cụ thể.
5. Full-text/code/novelty audits chưa hoàn tất.
6. P043 full-text/code audit chưa hoàn tất; Phase 2 đã dùng selected sections.
7. Phase 3 chưa certified unique gap.
8. Phase 4 closest-work/code audit còn thiếu với CoopQ/SPQE, FragCal-DC, OnPTQ, BALANCER, CSR và các đối thủ.
9. Chưa pin LLM checkpoints, tokenizer, datasets, code revisions và split hashes.
10. Chưa verified GPU access/provider/quota/concurrency.
11. Phase 5 chưa chạy official LLM pilots.
12. Các vòng Round 4–6 mở rộng scope về RAG, safety, packed kernels, VLM, diffusion, ICL và intervention; cần scope amendment nếu muốn cấp compute cho các nhánh này.
13. Không có main/backup candidate.
14. Phase 6 chưa được bắt đầu.

---

# 14. Next action — tiếp tục đúng trạng thái, không nhảy bước

Thứ tự được ghi trong V8.6:

1. Tiếp tục Phase 5; không tự chuyển Phase 6.
2. Xác minh GPU provider/access/SKU/quota/concurrency/license.
3. Pin checkpoint/tokenizer/dataset/code revisions và split hashes.
4. Chạy BF16 + RTN smoke test, kiểm tra parity.
5. Reproduce strong baselines.
6. Mở original M04 cheap tier 12h chỉ khi đủ admission.
7. Sau mỗi gate, quyết định kill/continue/scale theo protocol.
8. Chỉ thử AF/AG/AJ hoặc các phương pháp khác nếu có scope amendment và reallocation được phê duyệt.
9. Báo cáo raw logs, null/negative results, evidence level, CI, blockers và actual GPU-hours.
10. Không chuyển Phase 6 cho tới khi người dùng yêu cầu và gate được đáp ứng.

**Không tự cấp GPU cho Round 4–6.** Original M04 caps 12→36→72h vẫn là staged gates; tổng ceiling 120h/candidate chỉ là kế hoạch, không phải compute đã được cấp.

---

# 15. Prompt bắt đầu khung chat mới

Sao chép nguyên văn prompt sau sau khi tải ZIP V9.0 lên chat mới:

> Hãy giải nén và đọc toàn bộ gói `Quantization_AI_Full_Handoff_Phases_1-5_V9.0.zip`.
>
> Bắt đầu từ `MASTER_HANDOFF_PHASES_1_TO_5_V9.0.md`, sau đó đọc `COMPLETE_SOURCE_ARCHIVE_V8.6/README_CHUYEN_GIAO.md`, `PROMPT_TIEP_TUC.md`, `HO_SO_CHUYEN_GIAO.md`, `05_STATE/RESEARCH_STATUS.json` và `05_STATE/decision_log.md`.
>
> Tiếp nhận đầy đủ toàn bộ bối cảnh, mục tiêu, tài nguyên, kế hoạch, literature findings, technical reviews, research gaps, novelty boundaries, 34 ý tưởng Phase 4, 283 registry entries Phase 5 (có overlap), tất cả sáu vòng mở rộng giả thuyết, raw CPU diagnostics, proposed methods, pilot designs, baselines, metrics, kill criteria và các blockers.
>
> Không suy diễn những gì chưa được nguồn xác nhận. Phân biệt literature findings, hypotheses, CPU diagnostics và LLM-validated findings. Không claim novelty đã được chứng nhận; không coi các kết quả toy/CPU là kết quả LLM.
>
> Trạng thái mới nhất: Phase 1–4 CONDITIONAL; Phase 5 BLOCKED đối với LLM/GPU validation; GPU-hours đã dùng = 0; GPU quota chưa xác minh; chưa có main/backup; Phase 6–12 NOT_STARTED.
>
> Tiếp tục Phase 5 theo `COMPLETE_SOURCE_ARCHIVE_V8.6/PROMPT_TIEP_TUC.md`. Giữ nguyên original M04 pilots và staged caps 12→36→72h. Không cấp thêm GPU hoặc mở rộng sang các candidate mới nếu chưa có scope amendment và phê duyệt ngân sách. Không chuyển Phase 6 cho đến khi tôi yêu cầu.
>
> Mọi thực nghiệm phải có preregistered hypothesis, prediction, strong baseline, controls, primary metrics, kill criteria, split/model/code hashes, raw logs, actual resource accounting và reproducibility check. Giữ cả null/negative results.

---

# 16. Source archive map — toàn bộ nội dung gốc được giữ nguyên

`COMPLETE_SOURCE_ARCHIVE_V8.6/`

| Thư mục | Nội dung |
|---|---|
| `01_PLAN/` | Master plan 21 ngày (MD/PDF) |
| `02_RESEARCH_SEEDS/` | Research dossier, source guide, paper/repository seeds |
| `03_EXECUTION/` | GPU/experiment protocol, step output contract |
| `04_TEMPLATES/` | Experiment registry, hypothesis registry, findings, GPU ledger, novelty matrix, databases |
| `05_STATE/` | Current state, decision log, manifest |
| `outputs/step_01/` | Phase 1 report, paper/repo databases, source audit |
| `outputs/step_02/` | Phase 2 report, 30 paper reviews, 12 repo reviews, comparisons |
| `outputs/step_03/` | Phase 3 report, 20 gaps, novelty matrices, dispositions |
| `outputs/step_04/` | Phase 4 report, 34 ideas, 7 methods, 3 pilot designs, rejection log |
| `outputs/step_05/` | Phase 5 baseline, raw results, CPU scripts, hypothesis expansion |
| `outputs/step_05/round2/` | V8.2: 48 hypotheses, reanalysis, suites, source audit |
| `outputs/step_05/round3/` | V8.3: 42 hypotheses, upgrade edges, interactions, greedy replay |
| `outputs/step_05/round4/` | V8.4: 42 hypotheses, methods, tests, source audit |
| `outputs/step_05/round5/` | V8.5: 35 hypotheses, methods, novelty crosswalk, codeword diagnostic |
| `outputs/step_05/round6/` | V8.6: 36 hypotheses, methods, tests, SwiGLU diagnostic |
| `archive/` | Historical controls and prior handoff state (V3–V8.5) |

Source archive V8.6 contains 296 files (5,573,096 bytes before adding this V9.0 handoff), including Markdown, CSV, JSON, PDF, Python, XLSX, logs, HTML and archived ZIP. All are preserved in the V9.0 package.

---

# 17. Evidence and integrity notes

- V8.6 is the latest authoritative state available in this handoff.
- Historical source documents are retained as they were delivered; this master document does not rewrite them.
- The V8.5 prior manifest had stale version labeling; V8.6 notes that it rebuilt its manifest and that old V8.5 manifest must not be treated as current.
- New V9.0 checksums are provided separately in `MANIFEST_SHA256_V9.0.txt`.
- Any future change must create a new version and append decision log entries; do not overwrite this handoff.
- All date/version references should be interpreted according to each source document's own metadata.

**End of Master Handoff V9.0.**
