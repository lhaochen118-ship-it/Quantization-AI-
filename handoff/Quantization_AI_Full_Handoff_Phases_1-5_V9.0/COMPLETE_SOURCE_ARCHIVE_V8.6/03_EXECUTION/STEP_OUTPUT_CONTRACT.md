# Output contract — từng bước và cách chuyển giao

Mỗi bước: báo cáo PDF (kèm Markdown nguồn), structured outputs, raw evidence (nếu có), executive summary, blockers, gate verdict và next action. Tên .xlsx có thể thay bằng CSV nếu phù hợp, phải ghi rõ; không tạo báo cáo rỗng như kết quả đã hoàn thành. Đưa mọi output vào `outputs/step_XX/`, giữ dữ liệu trước, cập nhật state, manifest, tạo ZIP tích lũy và dừng chờ lệnh. Các file dưới đây là **tên output dự kiến**, chưa tồn tại như kết quả thực tế trong ZIP gốc.

| Step | Inputs | Output bắt buộc | Điều kiện hoàn thành |
|---|---|---|---|
| 01 | Seed papers/repos, prompt | 01_Research_Landscape.pdf; paper_database.csv; qualcomm_research.md; repository_database.csv; research_trends.md | Metadata có nguồn; coverage và trạng thái đọc; shortlist |
| 02 | Step 01 | 02_Deep_Technical_Review.pdf; paper_reviews/; repository_reviews/; method_comparison.xlsx; limitations.md | Closest methods hiểu đủ để reproduce/pilot; ghi missing code/full text |
| 03 | 01–02 | 03_Research_Gaps.pdf; novelty_matrix.xlsx; unsolved_problems.md; practical_problems.md | 15–25 gap mục tiêu; gap có closest-work evidence; phân biệt open vs conjecture |
| 04 | 03, dossier | 04_Research_Ideas.pdf; hypothesis_registry.json; idea_ranking.xlsx; candidate_proposals/ | 30–50 ý tưởng nếu đủ chất lượng; 5–10 proposal, 3 pilot candidates, controls/cost/kill |
| 05 | 04, compute verified | 05_Exploratory_Experiments.pdf; baseline_results.csv; preliminary_findings.md; hypothesis_validation.xlsx; failed_experiments.md; raw_results/ | Baselines sanity; evidence/support/refute/inconclusive, fair controls, budget log |
| 06 | 05, novelty | 06_Research_Selection.pdf; final_research_proposal.md; research_contributions.md; backup_direction.md; updated_experiment_plan.md | Chọn 1 main+1 backup hoặc no-go có lý do; gate ngày 5 |
| 07 | 06 | 07_Scientific_Discoveries.pdf; mathematical_analysis.tex; proofs.tex nếu có; mechanistic_analysis/; counterexamples.md | Core insight có kiểm chứng, scope, counterexamples; không bịa proof |
| 08 | 07 | 08_Proposed_Methods.pdf; algorithm_specification.md; src/proposed_method/; complexity_analysis.md; prototype_results.csv | Working prototype, tests, ablation core; chi phí có đo/ước tính phân biệt |
| 09 | 08 | 09_Method_Optimization.pdf; version_history.md; optimization_results.csv; failure_analysis.md; final_method/ | Version decisions, held-out protocol, freeze ngày 14 |
| 10 | 09 frozen | 10_Comprehensive_Experiments.pdf; main_results.csv; ablation_results.csv; scaling_results.csv; hardware_benchmarks.csv; figures/; reproduce/ | Claims có evidence, CI, same-budget, independent rerun; hardware claim nếu real kernel |
| 11 | 10, draft | 11_Internal_Peer_Review.pdf; reviewer_reports/; critical_weaknesses.md; revision_log.md; additional_experiments/; mock_rebuttal.md | Review 6 góc, severity, giải quyết critical issues hoặc ghi limitation |
| 12 | 01–11 | NeurIPS_Paper.pdf; Supplementary_Materials.pdf; Professor_Proposal.pdf; Professor_Presentation.pdf; Complete_Research_Report.pdf; Quantization_Research_Repository.zip | Manuscript/claims verified, repo reproducible, limitations, proposal, final handoff |

## Bước 1 — tiêu chuẩn chi tiết

Paper database: ID, title, authors, date/version, venue/status, URL/DOI, scope, precision/tensor, method, claim/source, limitations, code URL, reading stage, relevance, verified date, next action. Không cần đọc full-text tất cả 100–200 paper; chọn 20–30 deep review cho Bước 2. Qualcomm report phân biệt AI Research/VinAI/Residency; chứng minh affiliation bằng paper/official profile nếu gán attribution. Repository database: ID, URL, owner, official status, last checked commit/tag, license, supported tensor/model/backend, reproduce command nếu đã kiểm tra, issues, priority. Trends: taxonomy, timeline, closest works theo A/B/C, alternative direction, novelty threats, gaps provisional. Nguồn chính thức hoặc arXiv, không chỉ blog/mirror; ghi ngày và trạng thái preprint.

## Mỗi step report tối thiểu

1. Objective & scope; 2. What actually executed; 3. Evidence + sources/IDs; 4. Findings with uncertainty; 5. Rejected/failed ideas; 6. Files produced; 7. Budget planned/actual; 8. Gate status (PASS/CONDITIONAL/FAIL/BLOCKED); 9. Remaining limitations; 10. Next step and required access. Cập nhật `05_STATE` và archive. Không giả vờ đã thực hiện GPU/paper reading.

## Cơ chế bàn giao giữa chat

Tất cả tài liệu tích lũy trong root; update completed_steps chỉ khi gate đạt, record blocked/partial riêng; state.current_step luôn là bước tiếp theo được giao. Hash file quan trọng và manifest. ZIP tên `Quantization_AI_Handoff_StepXX_Vn.zip`. User có thể yêu cầu thực hiện bước tiếp theo ở cùng chat hoặc tải ZIP mới nhất sang chat khác. Không cần đọc lại raw log khổng lồ nếu có summary + manifest, nhưng phải kiểm tra nguồn bằng chứng khi dùng claim.
