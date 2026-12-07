# HỒ SƠ CHUYỂN GIAO NGHIÊN CỨU QUANTIZATION AI

**Gói V6.1 — chuyển giao sau Bước 3 | 05/12/2026**

V6.1 là bản bổ sung tài liệu bàn giao cho V6, không phải kết quả Bước 4. Mục đích: agent ở chat mới có thể tiếp tục đúng trạng thái mà không cần lịch sử hội thoại. Nội dung dưới đây là tổng hợp hồ sơ V6, không phải kiểm chứng độc lập lại các paper.

## 1. Mục tiêu và tài nguyên
- Nghiên cứu quantization có giá trị khoa học, hướng tới một bản thảo tiêu chuẩn NeurIPS, code có khả năng tái lập và proposal trình giáo sư. Không đảm bảo accept hay kết quả SOTA.
- Sprint 21 ngày, tuần 4 dự phòng; PTQ LLM là phạm vi mặc định, QAT chi phí thấp khi có căn cứ. Qualcomm AI Research/VinAI/AI Residency là nguồn ưu tiên, không giới hạn phạm vi tìm kiếm.
- Tài nguyên do người dùng cung cấp: 30 tài khoản GPU RTX PRO, 96 GB VRAM, 30 giờ/tài khoản/tuần; lý thuyết 900 GPU-hours/tuần, 2.700 giờ/3 tuần. Dự phòng 20% (540h), ngân sách chính 2.160h. Chưa xác minh nhà cung cấp, SKU, quota/reset, concurrency, quyền điều phối, CUDA/backend và khả năng ghép GPU. Ưu tiên job độc lập một GPU, không lách quota hoặc điều khoản dịch vụ.
- Mốc kế hoạch: shortlist ngày 3, chọn main/backup hoặc no-go ngày 5, freeze ngày 14, đánh giá held-out ngày 15–18, audit ngày 21. Đây là kế hoạch, không phải xác nhận đã đạt mốc.

## 2. Trạng thái tại thời điểm bàn giao
| Bước | Tình trạng | Output chính |
|---|---|---|
| 1 — Research Landscape | CONDITIONAL | 127 paper, 29 repo, shortlist 30 paper/12 repo |
| 2 — Deep Technical Review | CONDITIONAL | 30 hồ sơ paper, 12 hồ sơ repo, 10 technical findings |
| 3 — Research Gaps | CONDITIONAL | 20 gaps, 30 hypothesis dispositions, 12 nguồn mới và 2 nguồn mở lại |
| 4 — Research Ideas | NOT_STARTED | Chờ chỉ thị người dùng |
| 5–12 | NOT_STARTED | Không tự động tiến hành |

GPU-hours đã dùng: 0. Main candidate: null. Chưa có phát hiện thực nghiệm độc lập được xác nhận. `completed_steps` trong state là danh sách rỗng vì chưa có gate PASS; ba bước đã có deliverables nhưng còn điều kiện. `current_step: 3` là trạng thái lưu của V6, nghĩa là bước vừa thực hiện; `next_action` là chờ Bước 4. Không diễn giải current_step thành lệnh chạy lại Bước 3; output contract gốc dùng quy ước khác, khi thực thi bước mới phải ghi rõ bước vừa làm và bước tiếp theo.

## 3. Những kết luận phải giữ lại
Các kết luận dưới đây là đánh giá dựa trên tài liệu, không phải thực nghiệm của dự án. Kiểm tra lại nguồn gốc/phiên bản cụ thể trước khi dùng làm claim novelty.

- A (Function & Geometry-Aware): directional error, function-space sensitivity và cross-layer objective rộng đã bị bao phủ bởi FPTQuant, DRQ, TWLA, CASA, Where Compression Hurts và các phương pháp liên quan. Kết quả tangent interaction không nhất quán giữa kiến trúc; cần phân biệt sai số tuyến tính hóa với tương tác thật. Quantization Damage tạo đối chứng bắt buộc: cải thiện global granularity tại cùng budget.
- C (Decision-Preserving): OnPTQ đã dùng decision boundary và counterfactual rollout; OnQ và các công trình liên quan nghiên cứu trajectory/reasoning recovery. Không claim generic counterfactual calibration, token weighting hay on-policy distillation là mới. Hậu quả dài hạn, task utility, tool-call và chi phí reasoning còn là câu hỏi cần audit. Token inflation có thể làm mất lợi ích throughput.
- B (Temporal/Recurrent-State): STEPQuant, Preserving Updates, LoReS và Joint KV/State đã xử lý nhiều cơ chế temporal drift, update direction, lifetime allocation, stochastic rounding và joint allocation. Giữ B có chọn lọc, không tái đóng gói những cơ chế đã có.
- D (Hardware-Aware): FP4 formats có thể phản ứng khác nhau với rotation, scale, code search; không đồng nhất INT4/MXFP4/NVFP4. Hardware là điều kiện triển khai, không suy diễn speedup từ fake quantization.
- Ưu tiên provisional A/C; B chọn lọc, D bổ trợ. Không có main hay backup chính thức.

## 4. Danh mục gap chuyển sang Bước 4
20 gaps trong `outputs/step_03/novelty_matrix.csv` và `unsolved_problems.md`: 3 AUTHOR_LIMITATION, 7 REPORTED_LIMIT_SCOPE, 10 CONJECTURE; 17 KEEP, 3 SUPPORT_ONLY; số gap đã xác nhận độc đáo: 0.

| ID | Câu hỏi trọng tâm ưu tiên |
|---|---|
| G03-01 | Tương tác sai số phi cục bộ giữa các lớp |
| G03-02 | Ranh giới hiệu lực của linearization trên LLM INT2/3 |
| G03-03 | Sensitivity ranking có dự đoán allocation regret không? |
| G03-04 | Functional subspace có thắng global granularity cùng bộ nhớ không? |
| G03-07 | Hậu quả dài hạn và stochastic của token flip |
| G03-08 | Decision preservation có bảo toàn task utility không? |
| G03-09 | Sai quyết định tool-call/argument và hậu quả thực thi |
| G03-10 | Dự đoán, khống chế token inflation tại cùng success |

Đây là 8 gap ưu tiên khảo sát, không phải 8 phương pháp đã chọn. Không bỏ qua các gap khác nếu bằng chứng mới tốt hơn. Giữ mapping 30 hypothesis gốc trong `hypothesis_disposition.csv`; ý tưởng mới dùng ID riêng và link về nguồn, không ghi đè ID cũ.

## 5. Blockers cần xử lý theo ứng viên
- Bước 1: 61/127 paper mới sàng lọc qua index, 2 metadata thiếu tác giả, chưa xác minh attribution cụ thể AI Residency. 66 paper đã có kiểm tra trang riêng (53 abstract/excerpt, 13 metadata).
- Bước 2: 29 selected-section reviews, 1 abstract-only ban đầu (P043 đã mở được PDF và đọc một số phần ở Bước 3); chưa đọc hết appendix/proof, chưa clone/pin commit/smoke test repo.
- Bước 3: nguồn bổ sung có mức độ đọc không đồng đều; 10 gap là conjecture. Chưa có unique gap được chứng minh. Chưa có reproduction, chưa có GPU access được xác minh. DNS runtime từng cản clone.
- Đọc sâu closest work và code của các ứng viên có triển vọng trước khi claim novelty; không cần biến 61 index-only thành full review nếu không liên quan ứng viên, nhưng phải ghi coverage trung thực. Nếu nguồn không truy cập được, giữ trạng thái unverified.

## 6. Bước 4 — nhiệm vụ khi được người dùng yêu cầu
Thực hiện `PROMPT_TIEP_TUC.md` và output contract. Mục tiêu là 30–50 ý tưởng thực sự khác nhau nếu đủ chất lượng, 5–10 proposal kỹ thuật và 3 pilot candidates có kế hoạch sàng lọc. Đánh giá theo evidence/novelty, cơ chế, khả năng bác bỏ, tác động, feasibility và chi phí; không ép số lượng bằng cách đổi tên cùng một ý tưởng. Xếp hạng có căn cứ, uncertainty, ghi rõ trọng số nếu tự chọn. Không chạy pilot ở Bước 4 và không chọn main trước Bước 6.

Mỗi proposal: gap ID, closest-work citation và vị trí bằng chứng, core mechanism, mathematical formulation/assumptions, algorithm hoặc pseudocode, expected outcomes (giả thuyết), counterexamples, strong baselines, fair-budget controls, metrics, dữ liệu/splits, GPU cost cap, kill/revise/scale criteria, rủi ro triển khai và plan B. Ưu tiên test cheap/toy có khả năng phân biệt các giải thích cạnh tranh. Thiết kế pilot theo quota có điều kiện; tổng screening tuần 1 tối đa 360h, baseline 180h, không dùng reserve tùy tiện. Thời gian và cost chưa đo chỉ là ước tính.

## 7. Kỷ luật thực nghiệm và bàn giao
- Phân biệt literature claims, suy luận, conjecture, pilot result và reproduced result. Không bịa citations, proof, benchmark, GPU runs hay status.
- Same effective bytes (metadata, scale, residuals, phần không quantized), calibration cost và evaluation budget; calibration/dev/final test tách biệt. BF16 reference, RTN sanity, closest methods và global granularity control khi phù hợp. Paired prompts/seeds, confidence intervals, ghi cả kết quả âm tính và lỗi.
- Chỉ claim memory/latency thật khi đo real packed backend/kernel. Không sử dụng test để tune phương pháp đã freeze. Ghi revision, license, seed, env, hashes, logs.
- Mỗi bước: PDF + MD, structured output, raw evidence nếu có, findings, blockers, gate, budget, next action. Giữ toàn bộ dữ liệu cũ, cập nhật state/decision log/manifest, archive file thay đổi, xuất ZIP tích lũy, kiểm tra integrity rồi dừng chờ lệnh. Không hứa chạy nền.

## 8. Hướng dẫn mở chat mới
Upload ZIP V6.1 duy nhất. Yêu cầu agent đọc README, PROMPT, tài liệu này, state, output contract, dossier và các output cũ. Sau đó yêu cầu thực hiện riêng Bước 4. Nếu chỉ upload ZIP mà không yêu cầu chạy, agent chỉ tiếp nhận bối cảnh và dừng. Tài liệu V6.1 bổ sung hướng dẫn bàn giao; toàn bộ hồ sơ nghiên cứu V6 giữ nguyên nội dung.
